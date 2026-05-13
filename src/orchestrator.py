"""Orchestrates ingestion, retrieval strategies, evaluation, and RAG generation."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Set

from src.embedding import BaseEmbeddingModel, LocalSentenceTransformerEmbedder
from src.evaluation import doc_ids_from_results, evaluate_retrieval
from src.generation import RAGGenerator
from src.mock_vertexai import MockVertexGenerativeModel
from src.query_expansion import QueryExpander, default_expansion_config
from src.retrieval import AIEnhancedRetrieval, HybridRetriever, RawVectorSearch
from src.config import EngineConfig
from src.utils import chunk_text_by_sentences
from src.vector_store import RetrievalHit, VectorStore

logger = logging.getLogger(__name__)


def _hits_to_payload(results: Sequence[RetrievalHit]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for text, score, meta in results:
        out.append(
            {
                "text": text,
                "score": float(score),
                "metadata": dict(meta),
            }
        )
    return out


class RAGOrchestrator:
    """Ingest documents, run retrieval strategies, evaluate, and generate grounded answers."""

    def __init__(
        self,
        config: Optional[EngineConfig] = None,
        embedder: Optional[BaseEmbeddingModel] = None,
    ):
        self.config = config or EngineConfig()
        self.embedder = embedder or LocalSentenceTransformerEmbedder()
        self.vector_store: Optional[VectorStore] = None
        self.raw_retriever: Optional[RawVectorSearch] = None
        self.ai_retriever: Optional[AIEnhancedRetrieval] = None
        self.hybrid_retriever: Optional[HybridRetriever] = None
        self._chunk_texts: List[str] = []
        self._rag = RAGGenerator(MockVertexGenerativeModel())

    def ingest_documents(self, documents: Sequence[str]) -> None:
        """Chunk, embed, and index documents (rebuilds retrievers)."""
        logger.info("Ingesting %s raw documents", len(documents))
        chunks: List[Dict[str, Any]] = []
        global_idx = 0
        for doc_id, doc in enumerate(documents):
            parts = chunk_text_by_sentences(
                doc,
                max_words=self.config.chunk_max_words,
                overlap_words=self.config.chunk_overlap_words,
            )
            for chunk_id, text in enumerate(parts):
                if not text.strip():
                    continue
                chunks.append(
                    {
                        "text": text.strip(),
                        "metadata": {
                            "doc_id": doc_id,
                            "chunk_id": chunk_id,
                            "chunk_index": global_idx,
                        },
                    }
                )
                global_idx += 1

        if not chunks:
            logger.warning("No chunks produced from documents")
            return

        self._chunk_texts = [c["text"] for c in chunks]
        embeddings = self.embedder.embed_batch(self._chunk_texts)
        self.vector_store = VectorStore(
            dimension=self.embedder.dimension,
            similarity_metric=self.config.similarity_metric,
        )
        self.vector_store.add_documents(
            embeddings,
            self._chunk_texts,
            metadata=[c["metadata"] for c in chunks],
        )

        expander = QueryExpander(default_expansion_config())
        self.raw_retriever = RawVectorSearch(self.embedder, self.vector_store, self.config)
        self.ai_retriever = AIEnhancedRetrieval(
            self.embedder,
            self.vector_store,
            expander,
            self.config,
        )
        self.hybrid_retriever = HybridRetriever(
            self.embedder,
            self.vector_store,
            self._chunk_texts,
            self.config,
        )
        logger.info("Ingestion complete: %s chunks indexed", len(self._chunk_texts))

    def compare_strategies(self, query: str, k: Optional[int] = None) -> Dict[str, Any]:
        """Run Strategy A and B; expansion is computed once inside Strategy B."""
        if not self.raw_retriever or not self.ai_retriever:
            raise RuntimeError("Call ingest_documents before compare_strategies")
        k = k or self.config.retrieval_k
        raw_results = self.raw_retriever.retrieve(query, k=k)
        ai_results = self.ai_retriever.retrieve(query, k=k)
        expanded = self.ai_retriever.last_expanded_query
        return {
            "query": query,
            "strategy_a_raw_vector": {"results": _hits_to_payload(raw_results)},
            "strategy_b_ai_enhanced": {
                "expanded_query": expanded,
                "results": _hits_to_payload(ai_results),
            },
        }

    def hybrid_results(self, query: str, k: Optional[int] = None) -> List[Dict[str, Any]]:
        if not self.hybrid_retriever:
            raise RuntimeError("Call ingest_documents first")
        k = k or self.config.retrieval_k
        hits = self.hybrid_retriever.retrieve(query, k=k)
        return _hits_to_payload(hits)

    def evaluate_from_comparison(
        self,
        comparison: Dict[str, Any],
        relevant_doc_ids: Set[int],
        k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Metric bundle from an existing ``compare_strategies`` payload (no extra retrieval)."""
        k = k or self.config.retrieval_k
        a_ids = doc_ids_from_results(comparison["strategy_a_raw_vector"]["results"])
        b_ids = doc_ids_from_results(comparison["strategy_b_ai_enhanced"]["results"])
        m_a = evaluate_retrieval(relevant_doc_ids, a_ids, k=k)
        m_b = evaluate_retrieval(relevant_doc_ids, b_ids, k=k)
        winner = (
            "B"
            if m_b.ndcg_at_k > m_a.ndcg_at_k
            else ("A" if m_a.ndcg_at_k > m_b.ndcg_at_k else "tie")
        )
        return {
            "query": comparison["query"],
            "relevant_doc_ids": sorted(relevant_doc_ids),
            "strategy_a_metrics": m_a.as_dict(),
            "strategy_b_metrics": m_b.as_dict(),
            "winner_by_ndcg": winner,
        }

    def evaluate_strategies_for_qrels(
        self,
        query: str,
        relevant_doc_ids: Set[int],
        k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Compare strategies then score with labeled ``doc_id`` relevance."""
        comparison = self.compare_strategies(query, k=k)
        base = self.evaluate_from_comparison(comparison, relevant_doc_ids, k=k)
        return {**base, "comparison": comparison}

    def rag_answer_from_contexts(
        self,
        query: str,
        contexts: Sequence[str],
        *,
        strategy: str = "a",
        expanded_query: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run mock generation on supplied contexts (retrieval already done)."""
        answer = self._rag.answer(query, list(contexts))
        return {
            "query": query,
            "strategy": strategy,
            "expanded_query": expanded_query,
            "retrieved_contexts": list(contexts),
            "answer": answer,
        }

    def rag_with_strategy(
        self,
        query: str,
        strategy: str = "a",
        k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Full RAG path: retrieve with chosen strategy, then mock generative answer."""
        if not self.raw_retriever or not self.ai_retriever:
            raise RuntimeError("Call ingest_documents first")
        k = k or self.config.retrieval_k
        if strategy.lower() == "b":
            hits = self.ai_retriever.retrieve(query, k=k)
            expanded = self.ai_retriever.last_expanded_query
        else:
            hits = self.raw_retriever.retrieve(query, k=k)
            expanded = None
        contexts = [h[0] for h in hits]
        answer = self._rag.answer(query, contexts)
        return {
            "query": query,
            "strategy": strategy,
            "expanded_query": expanded,
            "retrieved_contexts": contexts,
            "answer": answer,
        }
