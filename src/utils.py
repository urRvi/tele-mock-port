"""Chunking, BM25, RRF fusion, hashing helpers, and score explanations."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Dict, List, Sequence, Tuple

from src.config import (
    DEFAULT_CHUNK_MAX_WORDS,
    DEFAULT_CHUNK_OVERLAP_WORDS,
    DEFAULT_RRF_K,
)


def stable_int_seed(text: str, salt: str = "") -> int:
    h = hashlib.sha256((salt + text).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


def _word_windows(text: str, max_words: int, overlap: int) -> List[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text.strip()] if text.strip() else []
    step = max(1, max_words - overlap)
    out: List[str] = []
    for i in range(0, len(words), step):
        w = words[i : i + max_words]
        if w:
            out.append(" ".join(w))
    return out


def chunk_text_by_sentences(
    text: str,
    max_words: int = DEFAULT_CHUNK_MAX_WORDS,
    overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
) -> List[str]:
    """
    Pack sentences into chunks up to max_words; oversized sentences use word windows.
    On flush, the next chunk starts with the last ``overlap_words`` words of the prior chunk.
    """
    text = text.strip()
    if not text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return _word_windows(text, max_words, overlap_words)

    chunks: List[str] = []
    buf: List[str] = []
    buf_w = 0
    si = 0
    while si < len(sentences):
        sent = sentences[si]
        sw = len(sent.split())
        if sw > max_words:
            if buf:
                chunks.append(" ".join(buf))
                buf, buf_w = [], 0
            chunks.extend(_word_windows(sent, max_words, overlap_words))
            si += 1
            continue
        if buf_w + sw > max_words and buf:
            chunks.append(" ".join(buf))
            tail = " ".join(buf).split()
            if overlap_words > 0 and len(tail) > overlap_words:
                tail = tail[-overlap_words:]
            else:
                tail = []
            buf = [" ".join(tail)] if tail else []
            buf_w = len(tail)
            continue
        buf.append(sent)
        buf_w += sw
        si += 1
    if buf:
        chunks.append(" ".join(buf))
    return chunks


class SimpleBM25:
    """Okapi BM25 for hybrid sparse retrieval (dependency-free)."""

    def __init__(self, corpus: Sequence[str], k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus = list(corpus)
        self.doc_tokens = [tokenize(d) for d in self.corpus]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.N = len(self.corpus)
        self.avgdl = sum(self.doc_len) / self.N if self.N else 0.0
        self.df: Dict[str, int] = {}
        for tokens in self.doc_tokens:
            for t in set(tokens):
                self.df[t] = self.df.get(t, 0) + 1

    def scores(self, query: str) -> List[float]:
        q_tokens = tokenize(query)
        scores = [0.0] * self.N
        avgdl = self.avgdl or 1.0
        for i, doc_t in enumerate(self.doc_tokens):
            dl = self.doc_len[i] or 1
            tf: Dict[str, int] = {}
            for t in doc_t:
                tf[t] = tf.get(t, 0) + 1
            s = 0.0
            for q in q_tokens:
                if q not in tf:
                    continue
                n_q = self.df.get(q, 0)
                idf = max(
                    0.0,
                    math.log((self.N - n_q + 0.5) / (n_q + 0.5) + 1.0),
                )
                f = tf[q]
                denom = f + self.k1 * (1 - self.b + self.b * dl / avgdl)
                s += idf * (f * (self.k1 + 1)) / (denom or 1.0)
            scores[i] = s
        return scores


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Tuple[int, float]]],
    k: int = DEFAULT_RRF_K,
) -> List[Tuple[int, float]]:
    """RRF over ranked lists of (chunk_index, weight)."""
    agg: Dict[int, float] = {}
    for lst in ranked_lists:
        for rank, (doc_idx, weight) in enumerate(lst, start=1):
            agg[doc_idx] = agg.get(doc_idx, 0.0) + weight * (1.0 / (k + rank))
    return sorted(agg.items(), key=lambda x: -x[1])


def explain_retrieval_score(
    metric: str,
    score: float,
) -> str:
    if metric == "cosine":
        return (
            f"cosine_proxy=inner_product={score:.4f} "
            f"(L2-normalized vectors; range [-1,1], higher is more similar)"
        )
    return f"euclidean_proxy=1/(1+d²)={score:.4f} (higher is closer in L2 space)"
