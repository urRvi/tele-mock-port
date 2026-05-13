"""Embedding backends: local sentence-transformers and abstractions for Vertex-style mocks."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


class BaseEmbeddingModel(ABC):
    """Pluggable dense encoder (local ST or mocked Vertex)."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        pass

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    @abstractmethod
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Return float32 array of shape (len(texts), dimension)."""


class LocalSentenceTransformerEmbedder(BaseEmbeddingModel):
    """Production path: sentence-transformers (MiniLM or any compatible model)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        logger.info("Loading sentence-transformers model: %s", model_name)
        self._model = SentenceTransformer(model_name)
        self._dimension = int(
            self._model.get_embedding_dimension()
            if hasattr(self._model, "get_embedding_dimension")
            else self._model.get_sentence_embedding_dimension()
        )
        logger.info("Embedding dimension: %s", self._dimension)

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        emb = self._model.encode(
            texts,
            normalize_embeddings=False,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float32)
