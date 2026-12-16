"""Unit and integration tests for PDF loading, chunking, FAISS retrieval, and pipeline errors."""

from io import BytesIO
import os
from pathlib import Path
from unittest.mock import MagicMock

from fpdf import FPDF
import numpy as np
import pytest

from app import (
    compute_corpus_fingerprint,
    format_extractive_answer,
    process_uploaded_files,
    prune_index_cache,
)

from rag.chunker import TextChunk, chunk_pages, chunk_text
from rag.embedder import Embedder
from rag.generator import NOT_FOUND_RESPONSE, AnswerGenerator, MissingAPIKeyError
from rag.loader import DocumentLoadError, PageText, load_pdf
from rag.pipeline import RAGPipeline
from rag.vector_store import FAISSVectorStore, SearchResult


def _make_pdf_bytes(pages_text: list[str]) -> BytesIO:
    """Helper to generate an in-memory PDF with extractable text pages."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Helvetica", "", 11)
    for text in pages_text:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 6, text)
    buffer = BytesIO(pdf.output())
    buffer.seek(0)
    return buffer


class TestChunker:
    """Tests for character chunking and page metadata preservation."""

    def test_short_text_returns_single_chunk(self) -> None:
        chunks = chunk_text("Short text fits in one chunk.", chunk_size=500, overlap=100)
        assert chunks == ["Short text fits in one chunk."]

    def test_long_text_produces_overlapping_chunks(self) -> None:
        sentences = [f"Sentence number {i} contains useful information." for i in range(40)]
        text = " ".join(sentences)
        chunks = chunk_text(text, chunk_size=250, overlap=50)

        assert len(chunks) > 3
        for chunk in chunks:
            assert len(chunk) <= 250

        # Adjacent chunks should share overlapping words/characters.
        overlap_tail = chunks[0][-30:]
        assert any(word in chunks[1] for word in overlap_tail.split() if len(word) > 3)

    def test_invalid_chunk_parameters_raise(self) -> None:
        with pytest.raises(ValueError):
            chunk_text("hello", chunk_size=0, overlap=0)
        with pytest.raises(ValueError):
            chunk_text("hello", chunk_size=100, overlap=100)

    def test_chunk_pages_preserves_source_and_page_metadata(self) -> None:
        pages = [
            PageText(source="manual.pdf", page=1, text="Alpha " * 120),
            PageText(source="manual.pdf", page=2, text="Beta content on page two."),
        ]
        chunks = chunk_pages(pages, chunk_size=300, overlap=50)

        page1_chunks = [c for c in chunks if c.page == 1]
        page2_chunks = [c for c in chunks if c.page == 2]

        assert len(page1_chunks) >= 2
        assert len(page2_chunks) == 1
        assert all(c.source == "manual.pdf" for c in chunks)
        assert page2_chunks[0].chunk_index == 0


class TestLoaderAndErrors:
    """Tests for PDF extraction and graceful failure on empty/scanned PDFs."""

    def test_load_pdf_extracts_page_numbers(self) -> None:
        pdf_stream = _make_pdf_bytes(["First page fact.", "Second page fact."])
        pages = load_pdf(pdf_stream, source_name="test.pdf")

        assert len(pages) == 2
        assert pages[0] == PageText(source="test.pdf", page=1, text="First page fact.")
        assert pages[1] == PageText(source="test.pdf", page=2, text="Second page fact.")

    def test_scanned_pdf_without_text_raises_document_load_error(self) -> None:
        # A PDF with a blank page simulates a scanned page with no text layer.
        blank_pdf = _make_pdf_bytes([""])
        with pytest.raises(DocumentLoadError, match="scanned or image-only"):
            load_pdf(blank_pdf, source_name="scanned.pdf")

    def test_corrupted_pdf_raises_document_load_error(self) -> None:
        bad_stream = BytesIO(b"not a pdf file at all")
        with pytest.raises(DocumentLoadError, match="Could not read"):
            load_pdf(bad_stream, source_name="broken.pdf")


class TestVectorStoreAndRetrieval:
    """Tests for FAISS indexing, disk persistence, and semantic retrieval."""

    def test_faiss_search_and_save_load_roundtrip(self, tmp_path: Path) -> None:
        chunks = [
            TextChunk("doc::p1::c0", "Cats love sleeping in sunlight.", "pets.pdf", 1, 0),
            TextChunk("doc::p2::c0", "FAISS performs fast vector similarity search.", "ai.pdf", 2, 0),
        ]
        embeddings = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

        store = FAISSVectorStore.build(embeddings, chunks)
        results = store.search(np.array([[0.05, 0.95, 0.0]], dtype=np.float32), top_k=1)

        assert len(results) == 1
        assert results[0].chunk.source == "ai.pdf"
        assert results[0].chunk.page == 2

        save_dir = tmp_path / "saved_index"
        store.save(save_dir)
        loaded = FAISSVectorStore.load(save_dir)
        loaded_results = loaded.search(np.array([[0.95, 0.05, 0.0]], dtype=np.float32), top_k=1)

        assert loaded.size == 2
        assert loaded_results[0].chunk.source == "pets.pdf"

    def test_faiss_normalizes_unnormalized_vectors_for_cosine_similarity(self) -> None:
        chunks = [
            TextChunk("a::p1::c0", "Small parallel vector", "a.pdf", 1, 0),
            TextChunk("b::p1::c0", "Huge skewed vector", "b.pdf", 1, 0),
        ]
        # Without L2 normalization, [100.0, 100.0] would outscore [1.0, 0.0] for query [2.0, 0.0].
        embeddings = np.array([[1.0, 0.0], [100.0, 100.0]], dtype=np.float32)
        store = FAISSVectorStore.build(embeddings, chunks)

        results = store.search(np.array([[2.0, 0.0]], dtype=np.float32), top_k=2)
        assert results[0].chunk.source == "a.pdf"
        assert results[0].score == pytest.approx(1.0, abs=1e-5)
        assert results[1].score == pytest.approx(1.0 / np.sqrt(2.0), abs=1e-5)

    def test_pipeline_retrieval_and_missing_api_key_handling(self) -> None:
        pdf_a = _make_pdf_bytes(
            [
                "The Eiffel Tower is located in Paris, France and was built in 1889.",
                "Photosynthesis converts sunlight into chemical energy in plant chloroplasts.",
            ]
        )

        embedder = Embedder()
        generator = AnswerGenerator(api_key="")
        # Force empty key even if environment happens to have one set.
        generator.api_key = ""
        generator._client = None

        pipeline = RAGPipeline(embedder=embedder, generator=generator)
        summary = pipeline.ingest_pdfs([("facts.pdf", pdf_a)], chunk_size=300, overlap=50)

        assert summary.processed_files == ["facts.pdf"]
        assert summary.total_pages == 2

        hits = pipeline.retrieve("Where is the Eiffel Tower located?", top_k=1)
        assert len(hits) == 1
        assert hits[0].chunk.page == 1

        with pytest.raises(MissingAPIKeyError):
            pipeline.ask("Where is the Eiffel Tower located?", top_k=1)

    def test_pipeline_ask_with_mocked_generator(self) -> None:
        pdf_stream = _make_pdf_bytes(["Mercury is the closest planet to the Sun."])
        mock_generator = MagicMock(spec=AnswerGenerator)
        mock_generator.generate.return_value = "Mercury is the closest planet to the Sun."

        pipeline = RAGPipeline(embedder=Embedder(), generator=mock_generator)
        pipeline.ingest_pdfs([("space.pdf", pdf_stream)], chunk_size=300, overlap=50)
        response = pipeline.ask("Which planet is closest to the Sun?", top_k=2)

        assert response.answer == "Mercury is the closest planet to the Sun."
        assert response.sources[0].chunk.source == "space.pdf"
        assert response.sources[0].chunk.page == 1
        assert NOT_FOUND_RESPONSE in response.prompt


class TestCacheInvalidation:
    """Tests for versioned cache keys, LRU eviction, and forced rebuilds."""

    def test_fingerprint_invalidates_on_any_input_change(self) -> None:
        base_files = [("doc.pdf", b"pdf-bytes-v1")]
        base = compute_corpus_fingerprint(
            base_files, chunk_size=500, overlap=100, model_name="all-MiniLM-L6-v2", cache_version="v2"
        )

        assert base != compute_corpus_fingerprint(
            [("doc.pdf", b"pdf-bytes-v2")], chunk_size=500, overlap=100, model_name="all-MiniLM-L6-v2", cache_version="v2"
        )
        assert base != compute_corpus_fingerprint(
            [("renamed.pdf", b"pdf-bytes-v1")], chunk_size=500, overlap=100, model_name="all-MiniLM-L6-v2", cache_version="v2"
        )
        assert base != compute_corpus_fingerprint(
            base_files, chunk_size=600, overlap=100, model_name="all-MiniLM-L6-v2", cache_version="v2"
        )
        assert base != compute_corpus_fingerprint(
            base_files, chunk_size=500, overlap=100, model_name="bge-small-en-v1.5", cache_version="v2"
        )
        assert base != compute_corpus_fingerprint(
            base_files, chunk_size=500, overlap=100, model_name="all-MiniLM-L6-v2", cache_version="v3"
        )

    def test_prune_index_cache_evicts_oldest_entries(self, tmp_path: Path) -> None:
        dirs = []
        for idx in range(4):
            d = tmp_path / f"cache_{idx}"
            d.mkdir()
            # Give deterministic increasing modification times.
            os.utime(d, (1000 + idx, 1000 + idx))
            dirs.append(d)

        removed = prune_index_cache(cache_dir=tmp_path, max_entries=2)
        remaining = sorted(p.name for p in tmp_path.iterdir())

        assert removed == 2
        assert remaining == ["cache_2", "cache_3"]

    def test_force_rebuild_bypasses_existing_cache(self, tmp_path: Path) -> None:
        pdf_bytes = _make_pdf_bytes(["Cache invalidation keeps RAG answers fresh."]).getvalue()

        class UploadStub:
            name = "cache_test.pdf"

            def getvalue(self) -> bytes:
                return pdf_bytes

        store1, summary1, from_cache1 = process_uploaded_files(
            [UploadStub()], chunk_size=500, cache_dir=tmp_path
        )
        assert store1 is not None
        assert summary1.total_chunks == 1
        assert from_cache1 is False

        _, _, from_cache2 = process_uploaded_files(
            [UploadStub()], chunk_size=500, cache_dir=tmp_path
        )
        assert from_cache2 is True

        _, _, from_cache3 = process_uploaded_files(
            [UploadStub()], chunk_size=500, force_rebuild=True, cache_dir=tmp_path
        )
        assert from_cache3 is False


class TestOfflineExtractiveMode:
    """Tests for confidence gating and sentence extraction in offline mode."""

    def test_low_similarity_returns_not_found_message(self) -> None:
        chunk = TextChunk("doc::p1::c0", "Apollo 11 landed on the Moon.", "apollo.pdf", 1, 0)
        low_match = [SearchResult(chunk=chunk, score=0.12)]

        answer = format_extractive_answer(low_match, question="chocolate cake recipe")
        assert NOT_FOUND_RESPONSE in answer

    def test_high_similarity_extracts_best_sentence_with_confidence(self) -> None:
        chunk = TextChunk(
            "doc::p2::c0",
            "Apollo 11 launched in July 1969. The astronauts collected 21.55 kg of lunar samples.",
            "apollo.pdf",
            2,
            0,
        )
        match = [SearchResult(chunk=chunk, score=0.72)]

        answer = format_extractive_answer(
            match,
            question="How much lunar sample did the astronauts collect?",
            embedder=Embedder(),
        )
        assert "High confidence" in answer
        assert "21.55 kg" in answer
        assert "Page 2" in answer
