"""RAG generation: abstract generative model + prompt assembly."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List


class BaseGenerativeModel(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        pass


class RAGGenerator:
    """Retrieval-augmented generation using any ``BaseGenerativeModel``."""

    def __init__(self, model: BaseGenerativeModel):
        self._model = model

    def build_prompt(self, query: str, contexts: List[str], max_chars_per_chunk: int = 900) -> str:
        blocks = []
        for i, c in enumerate(contexts, start=1):
            snippet = c.strip().replace("\r\n", "\n")
            if len(snippet) > max_chars_per_chunk:
                snippet = snippet[:max_chars_per_chunk] + "…"
            blocks.append(f"[{i}] {snippet}")
        joined = "\n\n".join(blocks)
        return (
            "You are a precise assistant. Answer using ONLY the context passages.\n"
            "If the context is insufficient, say what is missing.\n\n"
            f"Context passages:\n{joined}\n\n"
            f"User question: {query}\n\n"
            "Answer:"
        )

    def answer(self, query: str, contexts: List[str]) -> str:
        prompt = self.build_prompt(query, contexts)
        return self._model.generate(prompt)
