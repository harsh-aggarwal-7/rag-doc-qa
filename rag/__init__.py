"""Plain-Python RAG package for PDF document question answering."""

from rag.chunker import TextChunk, chunk_pages, chunk_text
from rag.embedder import DEFAULT_EMBEDDING_MODEL, Embedder
from rag.generator import (
    DEFAULT_LLM_MODEL,
    NOT_FOUND_RESPONSE,
    AnswerGenerator,
    GenerationError,
    MissingAPIKeyError,
    build_prompt,
)
from rag.loader import DocumentLoadError, PageText, load_pdf
from rag.pipeline import IngestionSummary, RAGPipeline, RAGResponse
from rag.vector_store import FAISSVectorStore, SearchResult

__all__ = [
    "AnswerGenerator",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_LLM_MODEL",
    "DocumentLoadError",
    "Embedder",
    "FAISSVectorStore",
    "GenerationError",
    "IngestionSummary",
    "MissingAPIKeyError",
    "NOT_FOUND_RESPONSE",
    "PageText",
    "RAGPipeline",
    "RAGResponse",
    "SearchResult",
    "TextChunk",
    "chunk_pages",
    "chunk_text",
    "build_prompt",
    "load_pdf",
]
