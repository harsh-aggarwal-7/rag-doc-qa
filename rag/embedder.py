"""Embedding model wrapper using sentence-transformers.

Turns text chunks and user questions into dense numeric vectors using
all-MiniLM-L6-v2 so semantically similar sentences sit close together in vector space.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class Embedder:
    """Wraps SentenceTransformer to produce L2-normalized float32 embeddings."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        """Load the sentence-transformer embedding model into memory.

        What: Initializes `SentenceTransformer` with `all-MiniLM-L6-v2`.
        Why: Loading the model once and reusing it avoids slow disk/network
        reloads on every query.
        """
        self.model_name = model_name
        try:
            self.model = SentenceTransformer(model_name)
        except Exception:
            # Fall back to the local HuggingFace cache when offline or behind a proxy.
            self.model = SentenceTransformer(model_name, local_files_only=True)

    @property
    def dimension(self) -> int:
        """Return the vector size produced by this embedding model.

        Why: FAISS needs to know the exact vector dimension (384 for MiniLM)
        when creating a new index.
        """
        dim = self.model.get_sentence_embedding_dimension()
        if dim is None:
            raise ValueError(f"Could not determine embedding dimension for {self.model_name}.")
        return int(dim)

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Convert a list of text strings into L2-normalized float32 vectors.

        What: Encodes document chunks in batches and normalizes each vector to unit length.
        Why: FAISS expects float32 arrays, and unit-length normalization lets
        inner-product search compute exact cosine similarity.
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.ascontiguousarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Convert a single user question into a 2D (1, dim) float32 vector.

        What: Encodes one query string for FAISS search.
        Why: FAISS `search()` requires a 2D matrix even when searching a single query.
        """
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query text cannot be empty.")
        return self.embed_texts([cleaned])
