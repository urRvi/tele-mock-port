import numpy as np
import pytest

from src.embedding import LocalSentenceTransformerEmbedder
from src.mock_vertexai import MockVertexTextEmbeddingModel, TextEmbeddingModel


def test_mock_vertex_text_embedding_deterministic():
    m = MockVertexTextEmbeddingModel(dimension=64)
    a = m.embed_batch(["hello", "hello"])
    np.testing.assert_array_almost_equal(a[0], a[1])


def test_mock_vertex_text_embedding_shape():
    m = MockVertexTextEmbeddingModel(dimension=48)
    e = m.embed_batch(["a", "b", "c"])
    assert e.shape == (3, 48)


def test_vertex_style_facade_get_embeddings():
    model = TextEmbeddingModel.from_pretrained("textembedding-gecko@003")
    out = model.get_embeddings(["foo", "bar"])
    assert len(out) == 2
    assert hasattr(out[0], "values")
    assert out[0].values.shape[0] == model.output_dimension


@pytest.mark.slow
def test_local_sentence_transformer_loads():
    emb = LocalSentenceTransformerEmbedder("all-MiniLM-L6-v2")
    v = emb.embed_one("test")
    assert v.shape == (emb.dimension,)
