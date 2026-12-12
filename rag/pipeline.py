"""End-to-end RAG pipeline tying loading, chunking, embedding, search, and generation together."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Union

from rag.chunker import TextChunk, chunk_pages
from rag.embedder import Embedder
from rag.generator import NOT_FOUND_RESPONSE, AnswerGenerator, build_prompt
from rag.loader import DocumentLoadError, PageText, load_pdf
from rag.vector_store import FAISSVectorStore, SearchResult

FileInput = Union[str, Path, tuple[str, BinaryIO]]


@dataclass
class IngestionSummary:
    """Reports what happened when processing a batch of uploaded PDFs."""

    processed_files: list[str] = field(default_factory=list)
    failed_files: dict[str, str] = field(default_factory=dict)
    total_pages: int = 0
    total_chunks: int = 0


@dataclass(frozen=True)
class RAGResponse:
    """Holds the generated answer, retrieved source chunks, and prompt used."""

    answer: str
    sources: list[SearchResult]
    prompt: str


class RAGPipeline:
    """Coordinates PDF ingestion, FAISS retrieval, and Gemini answer generation."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        generator: AnswerGenerator | None = None,
        vector_store: FAISSVectorStore | None = None,
    ) -> None:
        """Initialize the pipeline components.

        What: Accepts optional pre-loaded Embedder, AnswerGenerator, and FAISSVectorStore.
        Why: Passing cached instances (e.g., from Streamlit `@st.cache_resource`)
        keeps the app fast across reruns.
        """
        self.embedder = embedder or Embedder()
        self.generator = generator or AnswerGenerator()
        self.vector_store = vector_store

    def ingest_pdfs(
        self,
        files: list[FileInput],
        chunk_size: int = 500,
        overlap: int = 100,
    ) -> IngestionSummary:
        """Load, chunk, embed, and index one or more PDF files.

        What: Extracts text per page, splits into chunks, computes embeddings,
        and builds a fresh FAISS index.
        Why: Collecting per-file failures instead of crashing immediately lets
        valid PDFs succeed even if one uploaded file is empty or scanned.
        """
        summary = IngestionSummary()
        all_pages: list[PageText] = []

        for item in files:
            if isinstance(item, tuple):
                name, file_obj = item
                source_arg: Union[str, Path, BinaryIO] = file_obj
                display_name = name
            else:
                source_arg = item
                display_name = Path(item).name

            try:
                pages = load_pdf(source_arg, source_name=display_name)
                all_pages.extend(pages)
                summary.processed_files.append(display_name)
            except DocumentLoadError as exc:
                summary.failed_files[display_name] = str(exc)

        if not all_pages:
            self.vector_store = None
            return summary

        chunks: list[TextChunk] = chunk_pages(
            all_pages, chunk_size=chunk_size, overlap=overlap
        )
        if not chunks:
            self.vector_store = None
            return summary

        embeddings = self.embedder.embed_texts([chunk.text for chunk in chunks])
        self.vector_store = FAISSVectorStore.build(embeddings, chunks)

        summary.total_pages = len(all_pages)
        summary.total_chunks = len(chunks)
        return summary

    def retrieve(self, question: str, top_k: int = 4) -> list[SearchResult]:
        """Retrieve the top-k most relevant chunks for a user question.

        What: Embeds the question and searches the FAISS vector store.
        Why: Separating retrieval from generation makes it easy to evaluate
        retrieval hit rate independently of the LLM.
        """
        if self.vector_store is None or self.vector_store.size == 0:
            raise ValueError("No documents have been indexed yet.")

        query_vector = self.embedder.embed_query(question)
        return self.vector_store.search(query_vector, top_k=top_k)

    def ask(self, question: str, top_k: int = 4) -> RAGResponse:
        """Run full RAG: retrieve relevant chunks and generate a grounded answer.

        What: Finds top-k chunks, builds the prompt, and calls Gemini.
        Why: Gives the UI and CLI a single clean entry point for Q&A.
        """
        results = self.retrieve(question=question, top_k=top_k)
        if not results:
            return RAGResponse(answer=NOT_FOUND_RESPONSE, sources=[], prompt="")

        prompt = build_prompt(question=question, results=results)
        answer = self.generator.generate(question=question, results=results)
        return RAGResponse(answer=answer, sources=results, prompt=prompt)
