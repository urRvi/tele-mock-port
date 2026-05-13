"""Single source of truth for engine / benchmark tunables."""

from __future__ import annotations

from dataclasses import dataclass

# Chunking defaults (used by orchestrator and chunk_text_by_sentences)
DEFAULT_CHUNK_MAX_WORDS = 55
DEFAULT_CHUNK_OVERLAP_WORDS = 18

# Retrieval
DEFAULT_RETRIEVAL_K = 5
DEFAULT_MMR_LAMBDA = 0.55
DEFAULT_MMR_FETCH_MULTIPLIER = 4
DEFAULT_RRF_K = 60

# Hybrid fusion
DEFAULT_HYBRID_DENSE_WEIGHT = 0.65


@dataclass
class EngineConfig:
    """Central knobs for reproducible benchmarks and ingestion."""

    similarity_metric: str = "cosine"
    chunk_max_words: int = DEFAULT_CHUNK_MAX_WORDS
    chunk_overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS
    retrieval_k: int = DEFAULT_RETRIEVAL_K
    mmr_enabled: bool = True
    mmr_lambda: float = DEFAULT_MMR_LAMBDA
    mmr_fetch_multiplier: int = DEFAULT_MMR_FETCH_MULTIPLIER
    hybrid_enabled: bool = False
    hybrid_dense_weight: float = DEFAULT_HYBRID_DENSE_WEIGHT
    random_seed: int = 42
