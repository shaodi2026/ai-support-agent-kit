"""LLM provider interface.

The kit runs fully offline with :class:`LocalTemplateLLM`. To use a hosted
model (OpenAI, Claude, or any other API), implement the ``LLMProvider``
protocol in your own code and pass your instance to ``Responder``. Keep API
keys in environment variables or a secret manager in *your* deployment; this
package contains no keys and makes no network calls.
"""
from __future__ import annotations

import re
from typing import Protocol, runtime_checkable

from .ingest import Chunk
from .retrieval import tokenize


@runtime_checkable
class LLMProvider(Protocol):
    """Anything that can draft an answer from retrieved evidence."""

    def generate(self, question: str, evidence: list[Chunk]) -> str:
        """Return a draft answer grounded only in ``evidence``."""
        ...


def _best_sentences(question: str, chunk: Chunk, limit: int = 2) -> list[str]:
    body = "\n".join(
        line for line in chunk.text.splitlines() if not line.strip().startswith("#")
    )
    sentences = [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+", body) if s.strip()]
    if not sentences:
        return [chunk.text.strip()[:280]]
    query_terms = set(tokenize(question))
    scored = []
    for index, sentence in enumerate(sentences):
        overlap = len(query_terms & set(tokenize(sentence)))
        scored.append((-overlap, index, sentence))
    scored.sort()
    chosen = sorted(scored[:limit], key=lambda item: item[1])
    return [sentence for _, _, sentence in chosen]


class LocalTemplateLLM:
    """Deterministic offline 'LLM': composes answers from evidence sentences.

    It never invents facts: every sentence it emits is copied from a retrieved
    chunk and followed by that chunk's citation.
    """

    def generate(self, question: str, evidence: list[Chunk]) -> str:
        if not evidence:
            return ""
        parts: list[str] = []
        for chunk in evidence:
            for sentence in _best_sentences(question, chunk):
                text = sentence if sentence.endswith((".", "!", "?", "。", "！", "？")) else sentence + "."
                parts.append(f"{text} {chunk.citation}")
        return " ".join(parts)
