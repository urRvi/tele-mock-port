"""Retrieval strategies: dense-only, query expansion, optional BM25+dense hybrid."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

from src.embedding import BaseEmbeddingModel
from src.query_expansion import QueryExpander
from src.config import EngineConfig
from src.utils import SimpleBM25, reciprocal_rank_fusion
from src.vector_store import RetrievalHit, VectorStore

logger = logging.getLogger(__name__)


class RawVectorSearch:
    """Strategy A: embed the user query as-is, dense search (+ optional MMR)."""

    def __init__(self, embedder: BaseEmbeddingModel, vector_store: VectorStore, config: EngineConfig):
        self.embedder = embedder
        self.vector_store = vector_store
        self.config = config

    def retrieve(self, query: str, k: Optional[int] = None) -> List[RetrievalHit]:
        k = k or self.config.retrieval_k
        logger.info("Strategy A (raw dense): %r", query[:120])
        qe = self.embedder.embed_one(query)
        fetch = k * self.config.mmr_fetch_multiplier if self.config.mmr_enabled else None
        return self.vector_store.search(
            qe,
            k=k,
            fetch_k=fetch,
            mmr=self.config.mmr_enabled,
            mmr_lambda=self.config.mmr_lambda,
        )


class AIEnhancedRetrieval:
    """Strategy B: modular query expansion then dense search (+ optional MMR)."""

    def __init__(
        self,
        embedder: BaseEmbeddingModel,
        vector_store: VectorStore,
        expander: QueryExpander,
        config: EngineConfig,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.expander = expander
        self.config = config
        self._last_expanded_query: str = ""

    def expand_query(self, query: str) -> str:
        self._last_expanded_query = self.expander.expand(query)
        return self._last_expanded_query

    def retrieve(self, query: str, k: Optional[int] = None) -> List[RetrievalHit]:
        k = k or self.config.retrieval_k
        expanded = self.expand_query(query)
        logger.info("Strategy B (expanded dense): expanded_len=%s", len(expanded))
        qe = self.embedder.embed_one(expanded)
        fetch = k * self.config.mmr_fetch_multiplier if self.config.mmr_enabled else None
        return self.vector_store.search(
            qe,
            k=k,
            fetch_k=fetch,
            mmr=self.config.mmr_enabled,
            mmr_lambda=self.config.mmr_lambda,
        )

    @property
    def last_expanded_query(self) -> str:
        return self._last_expanded_query


class HybridRetriever:
    """Optional: BM25 + dense with reciprocal rank fusion (RRF)."""

    def __init__(
        self,
        embedder: BaseEmbeddingModel,
        vector_store: VectorStore,
        corpus: List[str],
        config: EngineConfig,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.config = config
        self._bm25 = SimpleBM25(corpus)
        if len(corpus) != vector_store.ntotal:
            logger.warning(
                "Hybrid corpus length %s != FAISS ntotal %s",
                len(corpus),
                vector_store.ntotal,
            )

    def retrieve(self, query: str, k: Optional[int] = None) -> List[RetrievalHit]:
        k = k or self.config.retrieval_k
        if not self.config.hybrid_enabled:
            return RawVectorSearch(self.embedder, self.vector_store, self.config).retrieve(query, k=k)

        qe = self.embedder.embed_one(query)
        if self.vector_store.normalize:
            q = np.asarray(qe, dtype=np.float32).reshape(1, -1)
            faiss.normalize_L2(q)
        else:
            q = np.asarray(qe, dtype=np.float32).reshape(1, -1)

        fetch = min(max(k * 8, 24), self.vector_store.ntotal)
        scores, indices = self.vector_store.index.search(q, fetch)
        idx_row = [int(i) for i in indices[0] if i >= 0]
        w_d = float(self.config.hybrid_dense_weight)
        dense_list = [(idx, w_d) for idx in idx_row]

        bm = self._bm25.scores(query)
        order = sorted(range(len(bm)), key=lambda i: -bm[i])
        cap = min(40, len(order))
        w_s = 1.0 - w_d
        sparse_list = [(order[r], w_s) for r in range(cap)]

        fused = reciprocal_rank_fusion([dense_list, sparse_list])
        top = fused[:k]

        results: List[RetrievalHit] = []
        for chunk_idx, rrf in top:
            text = self.vector_store.documents[chunk_idx]
            meta = dict(self.vector_store.metadata[chunk_idx])
            meta["hybrid_rrf"] = float(rrf)
            meta["score_explanation"] = (
                f"rrf_fusion_score={rrf:.4f} (BM25 + dense cosine ranks fused)"
            )
            results.append((text, float(rrf), meta))
        logger.info("Hybrid retrieval: returned %s chunks", len(results))
        return results
