# Retrieval benchmark: Strategy A vs Strategy B

This report accompanies `benchmark_results.json` produced by `python main.py`. It explains **what** is measured, **why** it matters, and **how** the system maps to a Vertex AI production deployment.

## Test environment

| Component | Choice |
|-----------|--------|
| Dense encoder | `sentence-transformers/all-MiniLM-L6-v2` (384-d) |
| Vector index | FAISS `IndexFlatIP` + per-vector L2 normalization (**cosine proxy**) |
| Chunking | Sentence-aware packing (`src/utils.py` + defaults from `src/config.py`) |
| Reranking | Optional **MMR** after over-fetching neighbors (diversity vs query similarity) |
| Strategy A | Raw query embedding |
| Strategy B | `QueryExpander` (synonyms + domain triggers + contextual tail) then embedding |
| Hybrid (flag) | BM25 over chunk corpus + dense ranks → **RRF** (`--hybrid`) |
| Ground truth | `data/ground_truth.json` lists **relevant `doc_id`** indices (0-based document order) |

## Benchmark queries (designed to be multi-facet)

1. **Kubernetes control plane + regional failure + RPO < 1h + split-brain** — requires control-plane ops, DR objectives, and database consistency language.  
2. **Edge burst traffic + GPU inference tail latency** — mixes edge shaping, observability/tail behavior, and GPU serving.  
3. **GitOps / canaries + synchronous replication + stateful stores** — ties progressive delivery to replication semantics.

Each query labels **three** parent documents as relevant; metrics are reported at **k = 5** by default.

## Evaluation metrics (document-level)

Retrieved chunks carry `metadata.doc_id` (parent document). Metrics compare **ordered** `doc_id` lists against qrels:

| Metric | Meaning |
|--------|---------|
| **Recall@k** | Fraction of labeled relevant docs found inside top‑k |
| **Precision@k** | Fraction of top‑k slots that hit a relevant doc |
| **MRR** | Reciprocal rank of the **first** relevant hit |
| **nDCG@k** | Discounted cumulative gain with binary relevance, IDCG-normalized |
| **Hit rate@k** | 1 if **any** relevant doc appears in top‑k |

**Why not raw cosine “% improvement”?** A higher inner product on an *expanded* query does **not** imply better user relevance. nDCG/MRR/Recall align with **labeled** intent.

### Interpreting Strategy B wins

Strategy B injects **lexical coverage** (e.g., `HPA`, `RPO`, `GitOps`, `mTLS`) that may better align with sparse or polysemous wording in the synthetic corpus. When B’s **nDCG@k** exceeds A’s, expansion likely **recovered vocabulary** the raw query omitted. Ties often mean the raw query was already well aligned with the embedding space.

## Cosine vs Euclidean (implementation note)

- **Cosine** (chosen): directions matter; length is normalized away—typical for sentence embeddings. Implemented as **L2 normalize + inner product** (`IndexFlatIP`).  
- **Euclidean**: `IndexFlatL2`; smaller distance ⇒ closer. The store maps scores to `1/(1+d²)` for a monotonic “higher is better” display field.

Use cosine when magnitude correlates with **token count noise** more than **semantic signal**; use Euclidean when absolute scale carries meaning (less common for text).

## Strategy comparison table (see JSON for live numbers)

After running `python main.py --k 5`, open `benchmark_results.json` → `queries[]` → `metrics` for exact values. The console prints:

- `strategy_a_metrics` / `strategy_b_metrics`  
- `winner_by_ndcg`  

## RAG completion (retrieval + generation)

Both strategies feed **top‑k chunk texts** into `RAGGenerator`, which prompts `MockVertexGenerativeModel` to emit a **short grounded summary** (mock/heuristic; **not** a live Gemini call). This satisfies the **“RAG”** requirement: *retrieve → condition → answer*.

## Production architecture: Vertex AI Vector Search / Matching Engine

1. **Embedder service** — Batch + online embedding via `TextEmbeddingModel` (Gecko family). Version embeddings with the model revision.  
2. **Index builder** — Materialize `(id, vector, restricts, crowding_tag)` rows; load into Matching Engine from GCS.  
3. **Query path** — Issue neighbor search with **filters** (namespace, tenant, ACL bitset). Consider **two-stage**: ANN recall → cross-encoder rerank.  
4. **Governance** — VPC-SC, CMEK, audit logs, rate limits, and index lifecycle (staging vs prod).  
5. **Evaluation in prod** — Log implicit feedback (clicks, thumbs) and periodic human labels; track nDCG/Recall offline on frozen holdout sets.

### Valid JSON index sketch (Matching Engine style fields)

Use Google’s REST/CLI schema; fields such as `dimensions`, `approximateNeighborsCount`, `distanceMeasureType`, and `algorithmConfig` depend on the chosen index config. Always align `distanceMeasureType` with whether vectors are normalized for **dot product** vs true **cosine distance**.

## Files to review

- `main.py` — CLI benchmark driver  
- `src/orchestrator.py` — ingest, compare, `evaluate_from_comparison`, RAG helpers  
- `src/evaluation.py` — metric definitions  
- `src/query_expansion.py` — expansion layers (fully local)  
- `src/mock_vertexai.py` — Vertex-shaped mocks  

## Reproducibility

- Pin dependency versions in CI.  
- Set `EngineConfig.random_seed` in `src/config.py` where RNG is used (mock embedder).  
- Record `generated_at` and CLI flags inside `benchmark_results.json` (already captured under `config`).
