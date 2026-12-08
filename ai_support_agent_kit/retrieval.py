"""Local retrieval: TF-IDF cosine + hashed-vector cosine, fused ranking.

Both scorers are implemented from scratch with the standard library only.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

from .ingest import Chunk

_ASCII_WORD = re.compile(r"[a-z0-9]+")
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did", "i", "you",
    "we", "they", "it", "this", "that", "to", "of", "in", "on", "for", "and",
    "or", "how", "what", "when", "where", "can", "could", "please", "my", "me",
    "your", "our", "with", "if", "be", "am", "have", "has", "will", "would",
}


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; CJK runs become unigrams + bigrams."""
    if not text:
        return []
    lowered = text.lower()
    tokens = [t for t in _ASCII_WORD.findall(lowered) if t not in STOPWORDS]
    for run in _CJK_RUN.findall(lowered):
        tokens.extend(run)
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float
    tfidf_score: float
    vector_score: float


class Retriever:
    """Dual-path local retriever over a fixed set of chunks."""

    def __init__(self, chunks: list[Chunk], vector_dim: int = 256,
                 tfidf_weight: float = 0.6, vector_weight: float = 0.4):
        self.chunks = list(chunks)
        self.vector_dim = vector_dim
        self.tfidf_weight = tfidf_weight
        self.vector_weight = vector_weight
        self._token_lists = [tokenize(c.text) for c in self.chunks]
        self._idf = self._compute_idf()
        self._tfidf_vectors = [self._tfidf_vector(t) for t in self._token_lists]
        self._hash_vectors = [self._hash_vector(t) for t in self._token_lists]

    def _compute_idf(self) -> dict[str, float]:
        n = len(self.chunks)
        df: Counter = Counter()
        for tokens in self._token_lists:
            df.update(set(tokens))
        return {term: math.log((1 + n) / (1 + count)) + 1.0 for term, count in df.items()}

    def _tfidf_vector(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        total = len(tokens)
        return {term: (count / total) * self._idf.get(term, 1.0) for term, count in counts.items()}

    def _hash_vector(self, tokens: list[str]) -> list[float]:
        """Signed feature hashing of term frequencies into a dense vector."""
        vector = [0.0] * self.vector_dim
        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.vector_dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 0:
            vector = [v / norm for v in vector]
        return vector

    @staticmethod
    def _sparse_cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        smaller, larger = (a, b) if len(a) <= len(b) else (b, a)
        dot = sum(value * larger.get(term, 0.0) for term, value in smaller.items())
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    @staticmethod
    def _dense_cosine(a: list[float], b: list[float]) -> float:
        # Vectors are L2-normalized at build time.
        return sum(x * y for x, y in zip(a, b))

    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        query_tokens = tokenize(query or "")
        if not query_tokens or not self.chunks:
            return []
        query_tfidf = self._tfidf_vector(query_tokens)
        query_hash = self._hash_vector(query_tokens)
        results: list[RetrievalResult] = []
        for i, chunk in enumerate(self.chunks):
            tfidf_score = self._sparse_cosine(query_tfidf, self._tfidf_vectors[i])
            vector_score = max(0.0, self._dense_cosine(query_hash, self._hash_vectors[i]))
            combined = self.tfidf_weight * tfidf_score + self.vector_weight * vector_score
            if combined > 0:
                results.append(
                    RetrievalResult(
                        chunk=chunk,
                        score=round(combined, 6),
                        tfidf_score=round(tfidf_score, 6),
                        vector_score=round(vector_score, 6),
                    )
                )
        results.sort(key=lambda r: (-r.score, r.chunk.chunk_id))
        return results[:top_k]
