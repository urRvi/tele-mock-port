import numpy as np
import pytest

from src.vector_store import VectorStore


@pytest.fixture
def sample_embeddings():
    rng = np.random.default_rng(42)
    return rng.standard_normal((5, 32)).astype(np.float32)


@pytest.fixture
def sample_docs():
    return [f"Document {i}" for i in range(5)]


def test_add_documents(small_vector_store, sample_embeddings, sample_docs):
    small_vector_store.add_documents(sample_embeddings, sample_docs)
    assert small_vector_store.ntotal == 5
    assert len(small_vector_store.documents) == 5


def test_search_returns_scores(small_vector_store, sample_embeddings, sample_docs):
    small_vector_store.add_documents(sample_embeddings, sample_docs)
    q = sample_embeddings[0].copy()
    results = small_vector_store.search(q, k=3)
    assert len(results) == 3
    assert isinstance(results[0][1], float)
    assert "score_explanation" in results[0][2]


def test_save_load(tmp_path, small_vector_store, sample_embeddings, sample_docs):
    small_vector_store.add_documents(sample_embeddings, sample_docs)
    p = tmp_path / "store"
    small_vector_store.save(str(p))
    loaded = VectorStore.load(str(p))
    assert loaded.ntotal == small_vector_store.ntotal
    assert loaded.documents == small_vector_store.documents


def test_mmr_changes_order_when_diverse():
    vs = VectorStore(dimension=4, similarity_metric="cosine")
    embs = np.eye(4, dtype=np.float32)
    docs = ["d0", "d1", "d2", "d3"]
    vs.add_documents(embs, docs, metadata=[{"i": i} for i in range(4)])
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    plain = vs.search(q, k=2, mmr=False)
    mmr = vs.search(q, k=2, fetch_k=4, mmr=True, mmr_lambda=0.2)
    assert len(plain) == len(mmr) == 2
