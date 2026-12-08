"""Document ingestion and chunking for .txt / .md knowledge bases."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown"}


@dataclass
class Chunk:
    """One retrievable piece of a source document."""

    chunk_id: int
    source: str
    title: str
    text: str
    metadata: dict = field(default_factory=dict)

    @property
    def citation(self) -> str:
        return f"[Source: {self.source}#{self.chunk_id}]"

    def to_dict(self) -> dict:
        return asdict(self)


def extract_title(text: str, source: str) -> str:
    """Use the first Markdown heading, else the first non-empty line, else the filename."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                return title[:120]
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:120]
    return Path(source).stem or "untitled"


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """Split an over-long paragraph on sentence boundaries, then by length."""
    sentences = re.split(r"(?<=[.!?。！？])\s+", paragraph)
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            for i in range(0, len(sentence), max_chars):
                pieces.append(sentence[i : i + max_chars])
            continue
        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            pieces.append(current)
            current = sentence
    if current:
        pieces.append(current)
    return pieces


def chunk_text(text: str, max_chars: int = 600) -> list[str]:
    """Split text into chunks on paragraph boundaries, respecting max_chars."""
    if max_chars < 50:
        raise ValueError("max_chars must be at least 50")
    if not text or not text.strip():
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    # Treat Markdown headings as their own paragraph boundary markers.
    normalized: list[str] = []
    for paragraph in paragraphs:
        normalized.extend(
            part.strip() for part in re.split(r"\n(?=#{1,6}\s)", paragraph) if part.strip()
        )
    chunks: list[str] = []
    current = ""
    for paragraph in normalized:
        pieces = (
            [paragraph] if len(paragraph) <= max_chars else _split_long_paragraph(paragraph, max_chars)
        )
        for piece in pieces:
            candidate = f"{current}\n\n{piece}".strip() if current else piece
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = piece
    if current:
        chunks.append(current)
    return chunks


def ingest_text(
    text: str, source: str, title: str | None = None, max_chars: int = 600, start_id: int = 0
) -> list[Chunk]:
    """Chunk a single in-memory document."""
    resolved_title = title or extract_title(text, source)
    return [
        Chunk(
            chunk_id=start_id + i,
            source=source,
            title=resolved_title,
            text=piece,
            metadata={"chunk_index": i},
        )
        for i, piece in enumerate(chunk_text(text, max_chars=max_chars))
    ]


def ingest_file(path: str | Path, max_chars: int = 600, start_id: int = 0) -> list[Chunk]:
    p = Path(path)
    if p.suffix.lower() not in SUPPORTED_SUFFIXES:
        return []
    text = p.read_text(encoding="utf-8", errors="replace")
    return ingest_text(text, source=p.name, max_chars=max_chars, start_id=start_id)


def ingest_directory(path: str | Path, max_chars: int = 600) -> list[Chunk]:
    """Ingest every .txt/.md file under a directory (recursively, sorted)."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"knowledge base directory not found: {root}")
    if root.is_file():
        return ingest_file(root, max_chars=max_chars)
    chunks: list[Chunk] = []
    for file_path in sorted(root.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_SUFFIXES:
            new_chunks = ingest_file(file_path, max_chars=max_chars, start_id=len(chunks))
            for chunk in new_chunks:
                chunk.metadata["relative_path"] = str(file_path.relative_to(root))
            chunks.extend(new_chunks)
    return chunks
