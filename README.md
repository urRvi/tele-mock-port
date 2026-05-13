# RAG Retrieval Engine

Local retrieval stack for comparing **raw dense search** vs **query-expanded dense search**, with optional hybrid sparse+dense fusion, IR-style evaluation against hand-labeled document IDs, and a small **mock RAG** path (retrieve chunks, then generate a short answer from context—no paid APIs).

---

## 1. Project overview

The codebase is a self-contained Python package: ingest markdown-style technical docs, chunk them, embed with `sentence-transformers`, index in **FAISS**, run two retrieval strategies side by side, score them with **Recall@K**, **Precision@K**, **MRR**, and **nDCG@K**, and write results to `benchmark_results.json`. Vertex-style embedding and chat APIs are **mocked** so the repo runs on a laptop without keys.

---

## 2. Problem statement

Short user queries often **under-specify** vocabulary that appears in the corpus (product names, acronyms, failure-mode terms). Pure dense retrieval can still work, but adding a controlled **expansion** step sometimes pulls rank lists closer to documents that use different surface forms. This project measures that tradeoff on a fixed corpus with explicit relevance labels—not to claim universal wins, but to show how you’d **instrument** and **compare** strategies the same way you would in a retrieval service.

---

## 3. Architecture overview

Rough data flow:

```
  sample_documents.txt
           |
           v
  +------------------+
  | chunk (utils)   |  sentence-aware windows, configurable size/overlap
  +--------+---------+
           |
           v
  +------------------+
  | embed (MiniLM)  |  BaseEmbeddingModel -> 384-d vectors
  +--------+---------+
           |
           v
  +------------------+
  | FAISS IndexFlatIP|  L2-normalized vectors -> inner product ~ cosine
  +--------+---------+
           |
     +-----+-----+
     |           |
     v           v
 Strategy A   Strategy B
 (raw query)  (QueryExpander -> expanded string -> embed)
     |           |
     +-----+-----+
           |
           v
  +------------------+     +------------------+
  | top-k chunks     |---->| metrics vs qrels |
  +------------------+     +------------------+
           |
           v
  +------------------+
  | RAGGenerator     |  mock generative model, context-only answer
  +------------------+
```

Orchestration lives in `src/orchestrator.py`; tunables in `src/config.py` (`EngineConfig`).

---

## 4. Retrieval pipeline

1. **Ingest** — Documents split on `Document N:` headers; each body chunked with overlap.  
2. **Embed** — Batch encode chunks; vectors stored with `doc_id`, `chunk_id`, `chunk_index` metadata.  
3. **Search** — Query vector vs index; cosine via normalize + inner product. Optional **MMR** re-ranks a larger candidate pool for diversity.  
4. **Optional hybrid** — BM25 scores over the same chunk corpus fused with dense ranks via **RRF** (`main.py --hybrid`).  
5. **Evaluation** — Retrieved chunks mapped to parent `doc_id`; compared to `data/ground_truth.json`.

---

## 5. Query expansion strategy

Strategy B does **not** call Google’s API. Expansion is **deterministic and configurable** in `src/query_expansion.py`: phrase-level synonym packs, regex-triggered domain keyword injections, deduplication, and a short generic tail. A separate `MockVertexGenerativeModel` can still consume the same expanded text for RAG-style prompts in tests or demos. The point is to separate **“retrieval query rewriting”** from **“live LLM vendor”** so benchmarks stay reproducible.

---

## 6. Tech stack

| Layer | Choice |
|--------|--------|
| Language | Python 3.10+ |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Vector search | `faiss-cpu` (flat index; exact search, good for small/medium corpora) |
| Numerics | `numpy` |
| Tests | `pytest` (fast path uses fake low-dim embedders; no HF download) |
| Packaging | `pyproject.toml` + editable install |

---

## 7. Folder structure

```
rag_retrieval_engine/
├── data/
│   ├── sample_documents.txt   # synthetic multi-topic corpus
│   └── ground_truth.json      # per-query relevant doc_id sets
├── src/
│   ├── config.py              # EngineConfig, defaults
│   ├── embedding.py           # BaseEmbeddingModel, local MiniLM
│   ├── vector_store.py        # FAISS wrapper, MMR, persistence hooks
│   ├── retrieval.py           # Strategy A / B, hybrid retriever
│   ├── query_expansion.py     # expansion rules
│   ├── orchestrator.py        # ingest, compare, evaluate, RAG helpers
│   ├── evaluation.py          # metrics, qrels loading
│   ├── generation.py          # RAG prompt + BaseGenerativeModel
│   ├── mock_vertexai.py       # Vertex-shaped mocks only
│   └── utils.py               # chunking, BM25, RRF, helpers
├── tests/
├── main.py                    # CLI benchmark driver
├── benchmark_results.json     # last run output (regenerate with main.py)
├── retrieval_benchmark.md   # written benchmark discussion
├── pyproject.toml
├── requirements.txt         # minimal pins; prefer editable install
└── README.md
```

---

## 8. Setup

From the project root:

```bash
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows

pip install -e ".[dev]"
```

`pip install -e .` pulls runtime deps from `pyproject.toml`; `[dev]` adds pytest. A minimal `requirements.txt` exists for environments that still use `pip install -r requirements.txt`—**authoritative versions live in `pyproject.toml`**.

---

## 9. Running the project

First run downloads the MiniLM weights from Hugging Face (~90MB class model).

```bash
python main.py --k 5
```

Useful flags:

```bash
python main.py --hybrid --k 8    # add BM25+dense RRF block to JSON output
python main.py --no-mmr          # disable MMR rerank inside vector search
```

Output: **`benchmark_results.json`** (per query: retrieval hits, metric dicts, mock RAG strings). Logs go to stderr at INFO by default.

---

## 10. Running tests

Fast suite (no transformer download):

```bash
python -m pytest -q -m "not slow"
```

Optional integration check that loads MiniLM:

```bash
python -m pytest -q tests/test_embedding.py::test_local_sentence_transformer_loads
```

---

## 11. Benchmarking

`main.py` reads `data/ground_truth.json` (list of queries + `relevant_doc_ids`). For each query it:

1. Runs Strategy A and B once (shared ingest, same `k`).  
2. Computes metrics from retrieved chunks’ parent documents.  
3. Builds mock RAG answers from the **same** top-k contexts (no duplicate retrieval for scoring vs generation in the benchmark path).

`retrieval_benchmark.md` goes deeper on interpretation and Vertex migration notes.

---

## 12. Evaluation metrics

Labels are **document-level** (`doc_id`); retrieval returns **chunks**, so metrics use the parent id of each hit in order.

- **Recall@K** — Of the documents marked relevant, how many appear among the top-K chunk slots (set-based on doc ids seen in the window).  
- **Precision@K** — Among the top-K retrieved **slots**, how many hit a relevant document.  
- **MRR (mean reciprocal rank)** — `1 / rank` of the first retrieved slot whose parent doc is relevant; `0` if none.  
- **nDCG@K** — Discounted cumulative gain with binary relevance, normalized by an ideal DCG; duplicate chunks from the same relevant doc only count the **first** hit so scores stay bounded at 1.0.  
- **Hit rate@K** — Binary: did any relevant doc show up in the top-K slots.

These are standard enough for interviews; they’re computed in `src/evaluation.py` from the JSON result lists `main.py` emits.

---

## 13. Cosine vs Euclidean similarity

**Cosine** is the default: text embeddings are often used for **direction** in space; length correlates weakly with “how important” a passage is. The store L2-normalizes vectors and uses **inner product** (`IndexFlatIP`), which equals cosine similarity for unit vectors.

**Euclidean** (`IndexFlatL2`) is available via `EngineConfig.similarity_metric` if you want to experiment; scores are mapped to a higher-is-better scalar for display. For this project’s sentence embeddings, cosine is the more conventional default.

---

## 14. Mock Vertex AI design

`src/mock_vertexai.py` provides small facades similar to SDK naming (`TextEmbeddingModel.from_pretrained`, `GenerativeModel`, embedding result objects with a `.values` vector). The **production path** uses real MiniLM through `BaseEmbeddingModel`; mocks exist so:

- CI and unit tests stay offline and deterministic.  
- You can show how you’d **swap** embedders behind one interface without checking in credentials.

The mock generator produces short answers from retrieved text using heuristics—it’s there to close the **RAG loop** in code, not to mimic Gemini quality.

---

## 15. Production migration strategy

A realistic move to Google Cloud would look like:

1. **Replace the embedder** with a thin adapter around Vertex `TextEmbeddingModel` (watch dimension changes; rebuild the index).  
2. **Move vectors** to managed vector search (Vertex AI Vector Search / Matching Engine): batch export from your chunk table, configure distance type consistent with normalization (dot product vs cosine distance naming in the product).  
3. **Wire auth** — workload identity, VPC-SC, per-tenant indexes or metadata filters for isolation.  
4. **Observability** — log query id, latency, index version, embedder model revision; keep an offline eval set to regression-test embedding or index upgrades.

Same orchestration code pattern applies: ingest job writes vectors; online path does retrieve → rerank → RAG.

---

## 16. Limitations

- Corpus is **small and synthetic**; numbers illustrate the **pipeline**, not production retrieval quality.  
- Flat FAISS is **exact brute force**—fine here; at scale you’d switch to IVF/HNSW or managed ANN.  
- Mock answers are **not** fact-checked against the web.  
- `MockVertexTextEmbeddingModel` is not interchangeable with MiniLM-indexed vectors unless dimensions and indexing match.

---

## 17. Future improvements

Cross-encoder reranking, metadata filters (ACL, product line), hybrid as default with tuned weights, proper async batch ingest, and a CI job that caches the HF model and runs `main.py` as a smoke benchmark.

---

## License / attribution

Model weights subject to their respective licenses (see Hugging Face model card for `all-MiniLM-L6-v2`). This repo’s code is written for assessment and learning use—add a license file if you open-source it publicly.
