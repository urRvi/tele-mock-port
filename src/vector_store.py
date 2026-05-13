"""FAISS vector store with cosine / Euclidean, optional MMR reranking, persistence."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import faiss
import numpy as np

from src.utils import explain_retrieval_score

logger = logging.getLogger(__name__)

RetrievalHit = Tuple[str, float, Dict]


class VectorStore:
    """Flat FAISS index + sidecar metadata; supports MMR when index is IndexFlat*."""

    def __init__(self, dimension: int, similarity_metric: str = "cosine"):
        self.dimension = dimension
        self.similarity_metric = similarity_metric
        self.documents: List[str] = []
        self.metadata: List[Dict] = []

        if similarity_metric == "cosine":
            self.index = faiss.IndexFlatIP(dimension)
            self.normalize = True
            logger.info("VectorStore: cosine similarity via L2-normalized inner product")
        elif similarity_metric == "euclidean":
            self.index = faiss.IndexFlatL2(dimension)
            self.normalize = False
            logger.info("VectorStore: Euclidean (L2) distance")
        else:
            raise ValueError(f"Unknown similarity metric: {similarity_metric}")

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal)

    def add_documents(
        self,
        embeddings: np.ndarray,
        documents: Sequence[str],
        metadata: Optional[Sequence[Dict]] = None,
    ) -> None:
        if len(embeddings) != len(documents):
            raise ValueError("Embeddings and documents length mismatch")
        emb = np.asarray(embeddings, dtype=np.float32, order="C")
        if emb.ndim != 2 or emb.shape[1] != self.dimension:
            raise ValueError(f"Expected shape (N,{self.dimension}), got {emb.shape}")

        if self.normalize:
            faiss.normalize_L2(emb)

        self.index.add(emb)
        self.documents.extend(documents)
        if metadata:
            self.metadata.extend(metadata)
        else:
            self.metadata.extend([{}] * len(documents))
        logger.info("VectorStore: added %s vectors; total=%s", len(documents), self.ntotal)

    def _reconstruct_vectors(self, indices: Sequence[int]) -> np.ndarray:
        out = np.zeros((len(indices), self.dimension), dtype=np.float32)
        for j, idx in enumerate(indices):
            if idx < 0:
                continue
            vec = self.index.reconstruct(int(idx))
            out[j] = np.asarray(vec, dtype=np.float32).reshape(-1)
        if self.normalize:
            faiss.normalize_L2(out)
        return out

    def _mmr_order(
        self,
        query_embedding: np.ndarray,
        candidate_indices: Sequence[int],
        _candidate_scores: Sequence[float],
        k: int,
        lambda_mult: float,
    ) -> List[int]:
        if not candidate_indices or k <= 0:
            return []
        idxs = [int(i) for i in candidate_indices if i >= 0]
        if not idxs:
            return []
        embs = self._reconstruct_vectors(idxs)
        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if self.normalize:
            q = q / (float(np.linalg.norm(q)) or 1.0)
        sim_q = (embs @ q).astype(np.float32)
        selected_local: List[int] = []
        pool = list(range(len(idxs)))
        while len(selected_local) < min(k, len(pool)):
            best_j = None
            best_mmr = -1e9
            for j in pool:
                div = 0.0
                if selected_local:
                    div = max(
                        float(np.dot(embs[j], embs[s]))
                        for s in selected_local
                    )
                mmr = float(lambda_mult) * float(sim_q[j]) - (1.0 - float(lambda_mult)) * div
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_j = j
            assert best_j is not None
            selected_local.append(best_j)
            pool.remove(best_j)
        return [idxs[j] for j in selected_local]

    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        *,
        fetch_k: Optional[int] = None,
        mmr: bool = False,
        mmr_lambda: float = 0.55,
    ) -> List[RetrievalHit]:
        if self.ntotal == 0:
            return []

        q = np.asarray(query_embedding, dtype=np.float32, order="C")
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if self.normalize:
            faiss.normalize_L2(q)

        want = min(k if not mmr else (fetch_k or k * 4), self.ntotal)
        scores, indices = self.index.search(q, want)

        idx_row = indices[0]
        score_row = scores[0]
        pairs = [(int(idx_row[i]), float(score_row[i])) for i in range(len(idx_row)) if idx_row[i] >= 0]

        if mmr and len(pairs) > 1 and k < len(pairs):
            idx_only = [p[0] for p in pairs]
            scores_only = [p[1] for p in pairs]
            ordered_idx = self._mmr_order(q.reshape(-1), idx_only, scores_only, k, mmr_lambda)
            idx_score = {i: s for i, s in pairs}
            pairs = [(i, idx_score[i]) for i in ordered_idx]

        results: List[RetrievalHit] = []
        for idx, score in pairs[:k]:
            meta = dict(self.metadata[idx])
            meta["score_explanation"] = explain_retrieval_score(self.similarity_metric, score)
            results.append((self.documents[idx], score, meta))
        return results

    def save(self, path: str) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(p / "index.faiss"))
        with open(p / "documents.pkl", "wb") as f:
            pickle.dump(
                {
                    "documents": self.documents,
                    "metadata": self.metadata,
                    "dimension": self.dimension,
                    "similarity_metric": self.similarity_metric,
                },
                f,
            )
        logger.info("VectorStore saved to %s", p)

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        p = Path(path)
        with open(p / "documents.pkl", "rb") as f:
            data = pickle.load(f)
        inst = cls(data["dimension"], data["similarity_metric"])
        inst.documents = data["documents"]
        inst.metadata = data["metadata"]
        inst.index = faiss.read_index(str(p / "index.faiss"))
        logger.info("VectorStore loaded from %s", p)
        return inst
