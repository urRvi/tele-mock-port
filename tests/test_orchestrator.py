from src.orchestrator import RAGOrchestrator
from src.config import EngineConfig

from tests.conftest import FakeEmbedder


def test_orchestrator_ingest_compare_and_rag(engine_config):
    cfg = EngineConfig(
        retrieval_k=2,
        mmr_enabled=False,
        chunk_max_words=50,
        chunk_overlap_words=10,
    )
    orch = RAGOrchestrator(config=cfg, embedder=FakeEmbedder(dimension=32))
    docs = [
        "Document A. Redis caching reduces database load for hot keys.",
        "Document B. Kubernetes HPA scales pods based on CPU metrics.",
    ]
    orch.ingest_documents(docs)
    cmp_ = orch.compare_strategies("scaling pods for CPU spikes", k=2)
    assert "strategy_a_raw_vector" in cmp_
    assert "expanded_query" in cmp_["strategy_b_ai_enhanced"]
    assert len(cmp_["strategy_a_raw_vector"]["results"]) == 2

    rag = orch.rag_with_strategy("What handles CPU spikes?", strategy="a", k=2)
    assert "answer" in rag and len(rag["answer"]) > 20

    metrics = orch.evaluate_strategies_for_qrels("What handles CPU spikes?", {1}, k=2)
    assert "strategy_a_metrics" in metrics
