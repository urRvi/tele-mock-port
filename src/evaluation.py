"""Retrieval evaluation: Recall@k, Precision@k, MRR, nDCG@k, hit rate."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Set


def recall_at_k(relevant: Set[int], retrieved: Sequence[int], k: int) -> float:
    if not relevant:
        return 0.0
    top = set(retrieved[:k])
    return len(relevant & top) / len(relevant)


def precision_at_k(relevant: Set[int], retrieved: Sequence[int], k: int) -> float:
    if k <= 0:
        return 0.0
    top = set(retrieved[:k])
    return len(relevant & top) / k


def hit_rate(relevant: Set[int], retrieved: Sequence[int], k: int) -> float:
    return 1.0 if relevant & set(retrieved[:k]) else 0.0


def mean_reciprocal_rank(relevant: Set[int], retrieved: Sequence[int]) -> float:
    for i, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / i
    return 0.0


def dcg(relevance_scores: Sequence[float]) -> float:
    s = 0.0
    for i, rel in enumerate(relevance_scores):
        gain = (2**rel - 1) if rel > 0 else 0.0
        s += gain / math.log2(i + 2)
    return s


def ndcg_at_k(relevant: Set[int], retrieved: Sequence[int], k: int) -> float:
    """Binary nDCG with **first-chunk-wins** per relevant document (avoids >1.0 with chunk duplicates)."""
    gains: List[float] = []
    seen_rel_hits: Set[int] = set()
    for did in retrieved[:k]:
        did = int(did)
        if did in relevant and did not in seen_rel_hits:
            gains.append(1.0)
            seen_rel_hits.add(did)
        else:
            gains.append(0.0)
    while len(gains) < k:
        gains.append(0.0)
    gains = gains[:k]
    ideal_scores = [1.0] * min(len(relevant), k) + [0.0] * max(0, k - len(relevant))
    ideal_scores = ideal_scores[:k]
    idcg = dcg(ideal_scores)
    if idcg <= 0:
        return 0.0
    return dcg(gains) / idcg


@dataclass
class RetrievalMetrics:
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    hit_rate_at_k: float
    k: int

    def as_dict(self) -> Dict[str, float]:
        return {
            f"recall@{self.k}": self.recall_at_k,
            f"precision@{self.k}": self.precision_at_k,
            "mrr": self.mrr,
            f"ndcg@{self.k}": self.ndcg_at_k,
            f"hit_rate@{self.k}": self.hit_rate_at_k,
        }


def evaluate_retrieval(
    relevant_doc_ids: Set[int],
    retrieved_doc_ids: Sequence[int],
    k: int,
) -> RetrievalMetrics:
    return RetrievalMetrics(
        recall_at_k=recall_at_k(relevant_doc_ids, retrieved_doc_ids, k),
        precision_at_k=precision_at_k(relevant_doc_ids, retrieved_doc_ids, k),
        mrr=mean_reciprocal_rank(relevant_doc_ids, retrieved_doc_ids),
        ndcg_at_k=ndcg_at_k(relevant_doc_ids, retrieved_doc_ids, k),
        hit_rate_at_k=hit_rate(relevant_doc_ids, retrieved_doc_ids, k),
        k=k,
    )


def load_ground_truth(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw
    return raw.get("queries", [])


def doc_ids_from_results(results: Sequence[Mapping[str, Any]]) -> List[int]:
    out: List[int] = []
    for r in results:
        meta = r.get("metadata") or {}
        did = meta.get("doc_id")
        if did is None:
            continue
        out.append(int(did))
    return out
