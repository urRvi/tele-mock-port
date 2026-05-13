#!/usr/bin/env python3
"""
Benchmark entrypoint: retrieval strategies, IR metrics, optional hybrid RAG, JSON export.
Run from repo root after ``pip install -e ".[dev]"`` (see README).
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set

from src.evaluation import load_ground_truth
from src.orchestrator import RAGOrchestrator
from src.config import EngineConfig

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("benchmark")


def load_documents(file_path: Path) -> List[str]:
    content = file_path.read_text(encoding="utf-8")
    documents: List[str] = []
    current: List[str] = []
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("Document ") and ":" in stripped:
            if current:
                documents.append("\n".join(current))
            current = [line]
        else:
            if stripped and not stripped.startswith("#"):
                current.append(line)
    if current:
        documents.append("\n".join(current))
    return documents


def build_ground_truth_map(entries: List[Dict[str, Any]]) -> Dict[str, Set[int]]:
    out: Dict[str, Set[int]] = {}
    for row in entries:
        q = row["query"].strip()
        ids = row.get("relevant_doc_ids") or row.get("relevant_docs") or []
        out[q] = {int(x) for x in ids}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG retrieval engine benchmark")
    parser.add_argument("--data", type=Path, default=Path("data/sample_documents.txt"))
    parser.add_argument("--qrels", type=Path, default=Path("data/ground_truth.json"))
    parser.add_argument("--output", type=Path, default=Path("benchmark_results.json"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--hybrid", action="store_true", help="Enable BM25+dense hybrid (Strategy A path only)")
    parser.add_argument("--no-mmr", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    data_path = args.data if args.data.is_absolute() else root / args.data
    qrels_path = args.qrels if args.qrels.is_absolute() else root / args.qrels
    output_path = args.output if args.output.is_absolute() else root / args.output

    cfg = EngineConfig(
        retrieval_k=args.k,
        hybrid_enabled=args.hybrid,
        mmr_enabled=not args.no_mmr,
        random_seed=args.seed,
    )
    orch = RAGOrchestrator(config=cfg)

    documents = load_documents(data_path)
    logger.info("Loaded %s documents from %s", len(documents), data_path)
    orch.ingest_documents(documents)

    gt_rows = load_ground_truth(qrels_path)
    gt_map = build_ground_truth_map(gt_rows)

    results: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "retrieval_k": cfg.retrieval_k,
            "mmr_enabled": cfg.mmr_enabled,
            "hybrid_enabled": cfg.hybrid_enabled,
            "similarity_metric": cfg.similarity_metric,
        },
        "queries": [],
    }

    print("\n" + "=" * 72)
    print("CONTEXT-AWARE RETRIEVAL + RAG BENCHMARK")
    print("Strategy A: raw dense | Strategy B: query expansion + dense")
    print("=" * 72 + "\n")

    for row in gt_rows:
        query = row["query"].strip()
        rel = gt_map.get(query, set())
        print("-" * 72)
        print(f"QUERY:\n{query}\n")

        cmp_ = orch.compare_strategies(query, k=cfg.retrieval_k)
        metrics = orch.evaluate_from_comparison(cmp_, rel, k=cfg.retrieval_k)
        ctx_a = [r["text"] for r in cmp_["strategy_a_raw_vector"]["results"]]
        ctx_b = [r["text"] for r in cmp_["strategy_b_ai_enhanced"]["results"]]
        exp = cmp_["strategy_b_ai_enhanced"]["expanded_query"]
        rag_a = orch.rag_answer_from_contexts(query, ctx_a, strategy="a")
        rag_b = orch.rag_answer_from_contexts(query, ctx_b, strategy="b", expanded_query=exp)

        hybrid_block = None
        if cfg.hybrid_enabled:
            hybrid_block = {"results": orch.hybrid_results(query, k=cfg.retrieval_k)}

        entry = {
            "query": query,
            "relevant_doc_ids": sorted(rel),
            "comparison": cmp_,
            "metrics": metrics,
            "rag_strategy_a": rag_a,
            "rag_strategy_b": rag_b,
            "hybrid_optional": hybrid_block,
        }
        results["queries"].append(entry)

        print("METRICS (higher is better; doc-level labels vs retrieved chunk parent doc_id)")
        print(f"  Strategy A: {metrics['strategy_a_metrics']}")
        print(f"  Strategy B: {metrics['strategy_b_metrics']}")
        print(f"  nDCG@{cfg.retrieval_k} winner: {metrics['winner_by_ndcg']}")
        print("\nRAG (mock generator, grounded on top-k contexts)")
        print(f"  [A] {rag_a['answer'][:280]}...")
        print(f"  [B] {rag_b['answer'][:280]}...")
        print()

    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 72)
    print(f"Wrote structured results to {output_path}")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
