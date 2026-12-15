"""FAISS vector store for fast similarity search and disk persistence.

Stores normalized chunk embeddings in a FAISS IndexFlatIP index alongside a
JSON metadata list mapping each vector position back to its TextChunk.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import faiss
import numpy as np

from rag.chunker import TextChunk


@dataclass(frozen=True)
class SearchResult:
    """Pairs a retrieved TextChunk with its cosine similarity score."""

    chunk: TextChunk
    score: float


class FAISSVectorStore:
    """Manages building, querying, saving, and loading a FAISS index."""

    INDEX_FILENAME = "index.faiss"
    METADATA_FILENAME = "chunks.json"

    def __init__(self, dimension: int) -> None:
        """Create an empty FAISS inner-product index for vectors of size `dimension`.

        What: Sets up `faiss.IndexFlatIP` and an aligned list of chunk metadata.
        Why: With L2-normalized vectors, inner product equals cosine similarity,
        which measures how close two meanings are regardless of text length.
        """
        if dimension <= 0:
            raise ValueError("Embedding dimension must be positive.")
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[TextChunk] = []

    @property
    def size(self) -> int:
        """Return the number of indexed chunks."""
        return len(self.chunks)

    @classmethod
    def build(
        cls, embeddings: np.ndarray, chunks: list[TextChunk]
    ) -> "FAISSVectorStore":
        """Build a populated FAISSVectorStore from embeddings and matching chunks.

        What: Infers vector dimension, creates the store, and adds all items.
        Why: Provides a clean one-step constructor when indexing a document batch.
        """
        if len(chunks) == 0:
            raise ValueError("Cannot build a vector store from an empty chunk list.")
        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array of shape (n_chunks, dim).")

        store = cls(dimension=embeddings.shape[1])
        store.add(embeddings, chunks)
        return store

    def add(self, embeddings: np.ndarray, chunks: list[TextChunk]) -> None:
        """Append new embeddings and their corresponding chunk metadata to the index.

        What: Copies vectors to float32, L2-normalizes them, and adds them to FAISS
        while keeping `self.chunks` aligned.
        Why: Vector IDs in FAISS are sequential integers (0, 1, 2...), so metadata
        must stay aligned, and L2 normalization guarantees IndexFlatIP computes
        exact cosine similarity even if callers pass unnormalized vectors.
        """
        if len(chunks) == 0:
            return

        # Copy before normalizing because faiss.normalize_L2 mutates in place.
        vectors = np.array(embeddings, dtype=np.float32, copy=True, order="C")
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Expected embeddings of shape (N, {self.dimension}), got {vectors.shape}."
            )
        if vectors.shape[0] != len(chunks):
            raise ValueError(
                f"Number of embeddings ({vectors.shape[0]}) must match number of chunks ({len(chunks)})."
            )

        faiss.normalize_L2(vectors)
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> list[SearchResult]:
        """Find the top-k most similar chunks for a query embedding.

        What: L2-normalizes the query vector, queries FAISS, and wraps matches.
        Why: Normalizing the query alongside normalized document vectors ensures
        IndexFlatIP returns true cosine similarity scores in [-1, 1].
        """
        if self.size == 0 or top_k <= 0:
            return []

        query_vec = np.array(query_embedding, dtype=np.float32, copy=True, order="C")
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)

        faiss.normalize_L2(query_vec)
        k = min(top_k, self.size)
        scores, indices = self.index.search(query_vec, k)

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or idx >= self.size:
                continue
            results.append(SearchResult(chunk=self.chunks[int(idx)], score=float(score)))

        return results

    def save(self, directory: str | Path) -> None:
        """Persist the FAISS index and chunk metadata to a directory on disk.

        What: Writes `index.faiss` and `chunks.json` inside `directory`.
        Why: Caching the index on disk avoids re-embedding unchanged PDFs.
        """
        target_dir = Path(directory)
        target_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(target_dir / self.INDEX_FILENAME))
        metadata = [asdict(chunk) for chunk in self.chunks]
        (target_dir / self.METADATA_FILENAME).write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> "FAISSVectorStore":
        """Load a previously saved FAISS index and chunk metadata from disk.

        What: Reads `index.faiss` and `chunks.json` back into a FAISSVectorStore.
        Why: Restoring a pre-built index makes app restarts and repeat runs instant.
        """
        source_dir = Path(directory)
        index_path = source_dir / cls.INDEX_FILENAME
        metadata_path = source_dir / cls.METADATA_FILENAME

        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"Saved FAISS index not found in '{source_dir}'."
            )

        index = faiss.read_index(str(index_path))
        raw_chunks = json.loads(metadata_path.read_text(encoding="utf-8"))
        chunks = [TextChunk(**item) for item in raw_chunks]

        store = cls(dimension=index.d)
        store.index = index
        store.chunks = chunks
        return store
