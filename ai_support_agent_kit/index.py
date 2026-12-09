"""Incremental knowledge-base index with JSON persistence.

:class:`IncrementalIndex` maintains an inverted index over help documents.
Adding, updating, or deleting a document touches only that document's
postings and document frequencies — the rest of the corpus is never
re-tokenized or rebuilt. Because IDF is derived at query time from the
maintained document frequencies, search scores after any sequence of
incremental updates are identical to a from-scratch rebuild over the same
final document set (proven by randomized differential tests).

Scoring mirrors :class:`~ai_support_agent_kit.retrieval.Retriever`:
TF-IDF cosine (weight 0.6) fused with hashed-vector cosine (weight 0.4).
Only chunks sharing at least one query term are scored (candidates come
from the inverted index), which keeps queries fast on large corpora and
avoids hash-collision noise. Results are ordered by score descending,
then ``(doc_id, chunk_index)`` so ordering is independent of insertion
history.

The index persists to JSON as the source documents plus configuration;
loading re-derives chunks deterministically, so a saved/loaded index
answers queries identically to the original.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .ingest import Chunk, extract_title, chunk_text
from .retrieval import RetrievalResult, tokenize

INDEX_FORMAT_VERSION = 1


@dataclass
class _ChunkRecord:
    doc_id: str
    chunk_index: int
    chunk: Chunk
    counts: Counter
    hash_vector: list
    # TF-IDF vector/norm cache, valid only for the corpus version stamped here.
    tfidf_version: int = -1
    tfidf_vector: dict = field(default_factory=dict)
    tfidf_norm: float = 0.0

    @property
    def key(self) -> tuple:
        return (self.doc_id, self.chunk_index)


@dataclass
class _Document:
    doc_id: str
    source: str
    title: str
    text: str
    records: list = field(default_factory=list)


class IncrementalIndex:
    """Inverted index supporting add / update / remove without full rebuilds."""

    def __init__(
        self,
        max_chars: int = 600,
        vector_dim: int = 256,
        tfidf_weight: float = 0.6,
        vector_weight: float = 0.4,
    ):
        if vector_dim < 8:
            raise ValueError("vector_dim must be at least 8")
        self.max_chars = max_chars
        self.vector_dim = vector_dim
        self.tfidf_weight = tfidf_weight
        self.vector_weight = vector_weight
        self._documents: dict[str, _Document] = {}
        self._records: dict[tuple, _ChunkRecord] = {}
        self._postings: dict[str, set] = {}
        self._df: Counter = Counter()
        self._next_chunk_id = 0
        self._version = 0
        self.chunks_touched_total = 0
        self.last_op_chunks_touched = 0

    # -- document operations -------------------------------------------------
    def add_document(
        self, doc_id: str, text: str, source: str | None = None, title: str | None = None
    ) -> int:
        """Index a new document; returns its chunk count. Rejects duplicates."""
        if not doc_id:
            raise ValueError("doc_id must not be empty")
        if doc_id in self._documents:
            raise ValueError(f"document already exists: {doc_id!r} (use update_document)")
        return self._index_document(doc_id, text, source or doc_id, title)

    def update_document(
        self, doc_id: str, text: str, source: str | None = None, title: str | None = None
    ) -> int:
        """Replace a document's content in place; returns its new chunk count."""
        if doc_id not in self._documents:
            raise KeyError(f"unknown document: {doc_id!r} (use add_document)")
        old = self._documents[doc_id]
        touched = self._remove_records(old)
        count = self._index_document(
            doc_id, text, source or old.source, title or old.title, replace=True
        )
        self.last_op_chunks_touched = touched + self.last_op_chunks_touched
        return count

    def remove_document(self, doc_id: str) -> int:
        """Delete a document and its postings; returns chunks removed."""
        document = self._documents.pop(doc_id, None)
        if document is None:
            raise KeyError(f"unknown document: {doc_id!r}")
        touched = self._remove_records(document)
        self.last_op_chunks_touched = touched
        return touched

    def _index_document(self, doc_id, text, source, title, replace=False) -> int:
        resolved_title = title or extract_title(text or "", source)
        pieces = chunk_text(text or "", max_chars=self.max_chars)
        document = _Document(doc_id=doc_id, source=source, title=resolved_title, text=text or "")
        touched = 0
        for index, piece in enumerate(pieces):
            chunk = Chunk(
                chunk_id=self._next_chunk_id,
                source=source,
                title=resolved_title,
                text=piece,
                metadata={"doc_id": doc_id, "chunk_index": index},
            )
            self._next_chunk_id += 1
            tokens = tokenize(piece)
            record = _ChunkRecord(
                doc_id=doc_id,
                chunk_index=index,
                chunk=chunk,
                counts=Counter(tokens),
                hash_vector=self._hash_vector(tokens),
            )
            document.records.append(record)
            self._records[record.key] = record
            for term in record.counts:
                self._postings.setdefault(term, set()).add(record.key)
                self._df[term] += 1
            touched += 1
        self._documents[doc_id] = document
        self._version += 1
        self.chunks_touched_total += touched
        self.last_op_chunks_touched = touched
        return touched

    def _remove_records(self, document: _Document) -> int:
        touched = 0
        for record in document.records:
            for term in record.counts:
                posting = self._postings.get(term)
                if posting is not None:
                    posting.discard(record.key)
                    if not posting:
                        del self._postings[term]
                self._df[term] -= 1
                if self._df[term] <= 0:
                    del self._df[term]
            self._records.pop(record.key, None)
            touched += 1
        if touched:
            self._version += 1
        self.chunks_touched_total += touched
        return touched

    # -- inspection ------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._documents)

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._documents

    @property
    def chunk_count(self) -> int:
        return len(self._records)

    @property
    def term_count(self) -> int:
        return len(self._df)

    def document_ids(self) -> list[str]:
        return sorted(self._documents)

    def chunks(self) -> list[Chunk]:
        """All chunks in deterministic (doc_id, chunk_index) order."""
        return [self._records[key].chunk for key in sorted(self._records)]

    def document_frequency(self, term: str) -> int:
        return self._df.get(term.lower(), 0)

    def stats(self) -> dict:
        return {
            "documents": len(self._documents),
            "chunks": self.chunk_count,
            "terms": self.term_count,
            "postings": sum(len(p) for p in self._postings.values()),
            "chunks_touched_total": self.chunks_touched_total,
            "last_op_chunks_touched": self.last_op_chunks_touched,
        }

    # -- scoring -----------------------------------------------------------------
    def _idf(self, term: str) -> float:
        n = self.chunk_count
        return math.log((1 + n) / (1 + self._df.get(term, 0))) + 1.0

    def _hash_vector(self, tokens: list[str]) -> list[float]:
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

    def _tfidf_vector(self, counts: Counter) -> dict[str, float]:
        total = sum(counts.values())
        if not total:
            return {}
        return {term: (count / total) * self._idf(term) for term, count in counts.items()}

    def _record_tfidf(self, record: _ChunkRecord) -> tuple[dict, float]:
        """Chunk TF-IDF vector and norm, cached per corpus version.

        IDF shifts whenever documents are added or removed, so cached
        vectors are stamped with the index version and recomputed lazily
        after any mutation; between mutations queries reuse them.
        """
        if record.tfidf_version != self._version:
            record.tfidf_vector = self._tfidf_vector(record.counts)
            record.tfidf_norm = math.sqrt(
                sum(v * v for v in record.tfidf_vector.values()))
            record.tfidf_version = self._version
        return record.tfidf_vector, record.tfidf_norm

    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        """Search via the inverted index; identical to a full rebuild's answer."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        query_tokens = tokenize(query or "")
        if not query_tokens or not self._records:
            return []
        candidate_keys: set = set()
        for term in set(query_tokens):
            candidate_keys.update(self._postings.get(term, ()))
        if not candidate_keys:
            return []
        query_tfidf = self._tfidf_vector(Counter(query_tokens))
        query_norm = math.sqrt(sum(v * v for v in query_tfidf.values()))
        query_hash = self._hash_vector(query_tokens)
        # The query hash vector has only a handful of nonzero entries (one
        # per distinct query token); dot over those instead of all dims.
        query_hash_nonzero = [(i, v) for i, v in enumerate(query_hash) if v]
        scored: list[tuple] = []
        for key in candidate_keys:
            record = self._records[key]
            chunk_tfidf, chunk_norm = self._record_tfidf(record)
            if query_norm and chunk_norm:
                dot = sum(value * chunk_tfidf.get(term, 0.0)
                          for term, value in query_tfidf.items())
                tfidf_score = dot / (query_norm * chunk_norm)
            else:
                tfidf_score = 0.0
            vector_score = max(
                0.0,
                sum(value * record.hash_vector[i] for i, value in query_hash_nonzero),
            )
            combined = self.tfidf_weight * tfidf_score + self.vector_weight * vector_score
            if combined > 0:
                scored.append((key, combined, tfidf_score, vector_score))
        scored.sort(key=lambda item: (-round(item[1], 6), item[0][0], item[0][1]))
        results: list[RetrievalResult] = []
        for key, combined, tfidf_score, vector_score in scored[:top_k]:
            results.append(
                RetrievalResult(
                    chunk=self._records[key].chunk,
                    score=round(combined, 6),
                    tfidf_score=round(tfidf_score, 6),
                    vector_score=round(vector_score, 6),
                )
            )
        return results

    # -- rebuild / persistence ---------------------------------------------------
    @classmethod
    def rebuild(cls, documents: dict, **config) -> "IncrementalIndex":
        """Build a fresh index from ``{doc_id: text}`` (reference construction)."""
        index = cls(**config)
        for doc_id in sorted(documents):
            entry = documents[doc_id]
            if isinstance(entry, dict):
                index.add_document(doc_id, entry.get("text", ""),
                                   source=entry.get("source"), title=entry.get("title"))
            else:
                index.add_document(doc_id, entry)
        return index

    def documents_snapshot(self) -> dict:
        """Current document set as ``{doc_id: {text, source, title}}``."""
        return {
            doc_id: {"text": doc.text, "source": doc.source, "title": doc.title}
            for doc_id, doc in self._documents.items()
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": INDEX_FORMAT_VERSION,
            "config": {
                "max_chars": self.max_chars,
                "vector_dim": self.vector_dim,
                "tfidf_weight": self.tfidf_weight,
                "vector_weight": self.vector_weight,
            },
            "documents": [
                {"doc_id": doc.doc_id, "source": doc.source,
                 "title": doc.title, "text": doc.text}
                for doc in (self._documents[k] for k in sorted(self._documents))
            ],
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "IncrementalIndex":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format_version") != INDEX_FORMAT_VERSION:
            raise ValueError(f"unsupported index format: {payload.get('format_version')!r}")
        index = cls(**payload.get("config", {}))
        for entry in payload.get("documents", []):
            index.add_document(entry["doc_id"], entry.get("text", ""),
                               source=entry.get("source"), title=entry.get("title"))
        return index

    def to_retriever(self):
        """Return a v1-style Retriever over the current chunks (compatibility)."""
        from .retrieval import Retriever

        return Retriever(self.chunks(), vector_dim=self.vector_dim,
                         tfidf_weight=self.tfidf_weight, vector_weight=self.vector_weight)
