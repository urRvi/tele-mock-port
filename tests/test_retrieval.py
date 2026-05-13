from src.query_expansion import QueryExpander, default_expansion_config
from src.retrieval import AIEnhancedRetrieval, RawVectorSearch
from src.config import EngineConfig
from src.vector_store import VectorStore

from tests.conftest import AxisEmbedder, FakeEmbedder


def test_raw_vector_search_ranks_expected_doc(engine_config):
    docs = [
        "zebra alpha unrelated",
        "kubernetes autoscaling HPA metrics server burst traffic",
        "cooking recipes pasta",
    ]
    q = "kubernetes horizontal pod autoscaler"
    emb = AxisEmbedder(8, {docs[0]: 0, docs[1]: 1, docs[2]: 2, q: 1})
    vs = VectorStore(dimension=8, similarity_metric="cosine")
    vs.add_documents(emb.embed_batch(docs), docs, metadata=[{"doc_id": i} for i in range(3)])
    raw = RawVectorSearch(emb, vs, engine_config)
    hits = raw.retrieve(q, k=2)
    assert hits[0][0] == docs[1]


def test_ai_enhanced_changes_query_and_retrieves(engine_config, small_vector_store):
    emb = FakeEmbedder(dimension=32)
    docs = ["aaa", "security JWT OAuth2 TLS RBAC encryption", "bbb"]
    small_vector_store.add_documents(
        emb.embed_batch(docs),
        docs,
        metadata=[{"doc_id": i} for i in range(3)],
    )
    expander = QueryExpander(default_expansion_config())
    ai = AIEnhancedRetrieval(emb, small_vector_store, expander, engine_config)
    hits = ai.retrieve("security", k=2)
    expanded = ai.last_expanded_query
    assert "JWT" in expanded or "authentication" in expanded.lower()
    assert len(hits) >= 1


def test_expand_query_non_empty():
    emb = FakeEmbedder()
    vs = VectorStore(32, similarity_metric="cosine")
    expander = QueryExpander(default_expansion_config())
    ai = AIEnhancedRetrieval(emb, vs, expander, EngineConfig(retrieval_k=2))
    assert len(ai.expand_query("peak load scenarios")) > 10
