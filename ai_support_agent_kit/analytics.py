"""JSONL session logging and support analytics."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .responder import Answer


class SessionLogger:
    """Append-only JSONL log of interactions and satisfaction ratings."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _append(self, record: dict) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_answer(self, answer: Answer, satisfaction: int | None = None) -> dict:
        if satisfaction is not None:
            self._validate_rating(satisfaction)
        record = {"type": "interaction", **answer.to_dict()}
        if satisfaction is not None:
            record["satisfaction"] = satisfaction
        self._append(record)
        return record

    def log_interaction(self, record: dict) -> None:
        entry = {"type": "interaction", **record}
        if entry.get("satisfaction") is not None:
            self._validate_rating(entry["satisfaction"])
        self._append(entry)

    def record_satisfaction(self, rating: int, question: str = "") -> dict:
        self._validate_rating(rating)
        record = {"type": "satisfaction", "satisfaction": rating, "question": question}
        self._append(record)
        return record

    @staticmethod
    def _validate_rating(rating: int) -> None:
        if not isinstance(rating, int) or not 1 <= rating <= 5:
            raise ValueError("satisfaction rating must be an integer between 1 and 5")


def load_records(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    records = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def compute_stats(records: list[dict]) -> dict:
    interactions = [r for r in records if r.get("type", "interaction") == "interaction"]
    total = len(interactions)
    escalated = sum(1 for r in interactions if r.get("escalate"))
    auto_resolved = total - escalated
    confidences = [float(r["confidence"]) for r in interactions if r.get("confidence") is not None]
    ratings = [int(r["satisfaction"]) for r in records if r.get("satisfaction") is not None]
    categories = Counter(r.get("category", "other") for r in interactions)
    priorities = Counter(r.get("priority", "normal") for r in interactions)
    return {
        "total_interactions": total,
        "auto_resolved": auto_resolved,
        "escalated": escalated,
        "auto_resolution_rate": round(auto_resolved / total, 4) if total else 0.0,
        "escalation_rate": round(escalated / total, 4) if total else 0.0,
        "category_distribution": dict(sorted(categories.items())),
        "priority_distribution": dict(sorted(priorities.items())),
        "average_confidence": round(sum(confidences) / len(confidences), 4) if confidences else 0.0,
        "satisfaction_count": len(ratings),
        "average_satisfaction": round(sum(ratings) / len(ratings), 4) if ratings else None,
    }


def stats_from_file(path: str | Path) -> dict:
    return compute_stats(load_records(path))
