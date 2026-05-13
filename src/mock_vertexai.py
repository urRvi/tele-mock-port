"""Vertex AI–style mocks: TextEmbeddingModel / GenerativeModel patterns, no API keys."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

import numpy as np

from src.embedding import BaseEmbeddingModel
from src.generation import BaseGenerativeModel
from src.utils import stable_int_seed

logger = logging.getLogger(__name__)


# --- Response shapes similar to vertexai preview objects ---


@dataclass
class MockTextEmbedding:
    """Mirrors embedding result objects exposing ``values`` / ``values`` property."""

    values: np.ndarray

    @property
    def embedding(self) -> np.ndarray:
        return self.values


class TextEmbeddingModel:
    """
    Vertex-style facade: ``TextEmbeddingModel.from_pretrained(name)`` then ``get_embeddings``.
    """

    def __init__(self, model_name: str, output_dimension: int = 768):
        self.model_name = model_name
        self.output_dimension = output_dimension

    @classmethod
    def from_pretrained(cls, model_name: str) -> "TextEmbeddingModel":
        logger.info("Mock TextEmbeddingModel.from_pretrained(%r)", model_name)
        dim = 768 if "gecko" in model_name.lower() or "embedding" in model_name.lower() else 384
        return cls(model_name=model_name, output_dimension=dim)

    def get_embeddings(self, texts: List[str]) -> List[MockTextEmbedding]:
        vectors = MockVertexTextEmbeddingModel(self.output_dimension).embed_batch(texts)
        return [MockTextEmbedding(vectors[i]) for i in range(len(texts))]


class MockVertexTextEmbeddingModel(BaseEmbeddingModel):
    """
    Deterministic pseudo-embeddings (no global RNG): usable for tests and dry-runs.
    Not compatible with an index built using MiniLM unless dimensions match.
    """

    def __init__(self, dimension: int = 768, seed_salt: str = "mock_vertex_embed"):
        self._dimension = dimension
        self._seed_salt = seed_salt

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for i, t in enumerate(texts):
            rng = np.random.default_rng(stable_int_seed(t, self._seed_salt))
            v = rng.standard_normal(self._dimension).astype(np.float32)
            n = float(np.linalg.norm(v)) or 1.0
            out[i] = v / n
        return out


class MockResponse:
    def __init__(self, text: str):
        self.text = text

    @property
    def candidates(self) -> List["MockCandidate"]:
        return [MockCandidate(self.text)]


class MockCandidate:
    def __init__(self, text: str):
        self.text = text


class GenerativeModel:
    """Vertex-style ``GenerativeModel(model_name)`` with ``generate_content``."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._inner = MockVertexGenerativeModel(model_name=model_name)

    def generate_content(self, prompt: str) -> MockResponse:
        text = self._inner.generate(prompt)
        return MockResponse(text)


class MockVertexGenerativeModel(BaseGenerativeModel):
    """
    Mock generative backend: query expansion prompts and RAG answer prompts.
    No external calls; patterns are stable for assessment demos.
    """

    def __init__(self, model_name: str = "gemini-1.5-flash"):
        self.model_name = model_name

    def generate(self, prompt: str) -> str:
        if "Original query:" in prompt and "Expanded query:" in prompt:
            return self._expand_search_query(prompt)
        if "Answer using ONLY" in prompt or "Context passages" in prompt:
            return self._rag_answer(prompt)
        return self._generic_completion(prompt)

    def generate_content(self, prompt: str) -> MockResponse:
        return MockResponse(self.generate(prompt))

    def _expand_search_query(self, prompt: str) -> str:
        original = ""
        for line in prompt.splitlines():
            if line.strip().startswith("Original query:"):
                original = line.split(":", 1)[1].strip()
                break
        if not original:
            return ""
        from src.query_expansion import default_expansion_config, expand_query

        return expand_query(original, default_expansion_config())

    def _rag_answer(self, prompt: str) -> str:
        q = ""
        m = re.search(r"User question:\s*(.+)", prompt)
        if m:
            q = m.group(1).strip()
        ctx = re.findall(r"^\[(\d+)\]\s*(.+)$", prompt, re.MULTILINE)
        snippets = [t.strip() for _, t in ctx[:5] if t.strip()]
        if not snippets:
            return "No grounded context was retrieved for this question."
        key_terms: List[str] = []
        for s in snippets:
            for term in (
                "autoscaling",
                "HPA",
                "Kubernetes",
                "Redis",
                "cache",
                "Kafka",
                "JWT",
                "TLS",
                "RBAC",
                "Prometheus",
                "Grafana",
                "Istio",
                "API gateway",
                "rate limit",
                "replication",
                "RPO",
                "RTO",
                "GPU",
                "inference",
                "Argo CD",
                "GitOps",
            ):
                if term.lower() in s.lower() and term not in key_terms:
                    key_terms.append(term)
        terms_preview = ", ".join(key_terms[:8]) if key_terms else ", ".join(
            " ".join(s.split()[:4]) for s in snippets[:3]
        )
        lead = q[:1].upper() + q[1:] if q else "Based on the documentation"
        if lead and not lead.endswith("?"):
            lead = f"Regarding your question ({lead[:120]}), "
        else:
            lead = "Based on the internal documentation, "
        return (
            f"{lead}the system addresses this using {terms_preview}. "
            f"See the cited passages for configuration and operational detail."
        )

    def _generic_completion(self, prompt: str) -> str:
        head = prompt.strip().splitlines()[0][:200]
        return f"[mock-generative] Summarized intent: {head}"
