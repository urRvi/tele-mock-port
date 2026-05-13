"""Shared fixtures: deterministic lightweight embedder (no model download)."""

from __future__ import annotations

import numpy as np
import pytest

from src.embedding import BaseEmbeddingModel
from src.config import EngineConfig
from src.vector_store import VectorStore


class AxisEmbedder(BaseEmbeddingModel):
    """Maps known strings to orthogonal one-hot axes for deterministic ranking tests."""

    def __init__(self, dimension: int, text_to_axis: dict[str, int]):
        self._dim = dimension
        self._map = dict(text_to_axis)

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, t in enumerate(texts):
            j = self._map.get(t, min(i, self._dim - 1))
            out[i, j % self._dim] = 1.0
        return out


class FakeEmbedder(BaseEmbeddingModel):
    """Low-dimensional deterministic encoder for unit tests."""

    def __init__(self, dimension: int = 32, seed: int = 0):
        self._dim = dimension
        self._seed = seed

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, t in enumerate(texts):
            rng = np.random.default_rng(self._seed + hash(t) % 10_000 + i)
            v = rng.standard_normal(self._dim).astype(np.float32)
            n = float(np.linalg.norm(v)) or 1.0
            out[i] = v / n
        return out


@pytest.fixture
def engine_config() -> EngineConfig:
    return EngineConfig(
        retrieval_k=3,
        mmr_enabled=False,
        hybrid_enabled=False,
        chunk_max_words=40,
        chunk_overlap_words=8,
    )


@pytest.fixture
def small_vector_store() -> VectorStore:
    return VectorStore(dimension=32, similarity_metric="cosine")
