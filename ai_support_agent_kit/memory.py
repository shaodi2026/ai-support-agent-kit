"""Multi-turn conversation memory: per-session turns, slots, expiry, capacity.

A :class:`MemoryStore` keeps, for each ``session_id``, the most recent N
question/answer turns plus confirmed slots (order id, amount, email, ...).
Follow-up questions that lean on context ("What about the express option?",
"那退款呢") are expanded with the previous turn's topic terms so retrieval
sees a self-contained query.

Memory is bounded three ways, all configurable: a per-session turn cap, a
global session cap with least-recently-used eviction, and a TTL after which
idle sessions expire. The clock is injectable so expiry is testable offline.
"""
from __future__ import annotations

import re
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Callable

from .retrieval import tokenize

# Phrases that signal a question depends on earlier context. Bare pronouns
# are deliberately excluded: short pronoun questions ("How much does it
# cost?") are already caught by the short-question rule in is_followup,
# while sentences like "This is terrible, I want a refund!" are standalone.
_FOLLOWUP_MARKERS = [
    "what about", "how about", "and the", "and what", "then", "also",
    "that one", "this one", "the other", "instead", "same",
    "那", "这个", "那个", "呢", "还有", "那么", "它", "这个呢", "那如果",
]
_ORDER_RE = re.compile(
    r"(?:order|订单)\s*(?:number|no\.?|#|号|编号)?\s*[:：#]?\s*([A-Za-z0-9][A-Za-z0-9\-]{3,})",
    re.I,
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_AMOUNT_RE = re.compile(r"(?:[$¥￥]|usd|rmb|cny)\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:dollars?|yuan|元)", re.I)
_PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")

MAX_TOPIC_TERMS = 8


@dataclass
class Turn:
    """One question/answer exchange inside a session."""

    question: str
    answer_text: str = ""
    category: str = "other"
    resolved_query: str = ""
    slots: dict = field(default_factory=dict)
    timestamp: float = 0.0

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer_text": self.answer_text,
            "category": self.category,
            "resolved_query": self.resolved_query,
            "slots": dict(self.slots),
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Turn":
        return cls(
            question=data.get("question", ""),
            answer_text=data.get("answer_text", ""),
            category=data.get("category", "other"),
            resolved_query=data.get("resolved_query", ""),
            slots=dict(data.get("slots", {})),
            timestamp=float(data.get("timestamp", 0.0)),
        )


@dataclass
class Session:
    """State for one conversation: recent turns plus confirmed slots."""

    session_id: str
    max_turns: int = 10
    turns: deque = field(default_factory=deque)
    slots: dict = field(default_factory=dict)
    created_at: float = 0.0
    last_active_at: float = 0.0

    @property
    def topic(self) -> str:
        """Category of the most recent turn, or 'other' when empty."""
        return self.turns[-1].category if self.turns else "other"

    def topic_terms(self) -> list[str]:
        """Distinctive terms of the most recent turn's resolved query.

        Only the latest turn contributes; because a follow-up's resolved
        query already carries the previous topic forward, chains of
        follow-ups keep their context without leaking stale terms from
        older, unrelated turns.
        """
        if not self.turns:
            return []
        last = self.turns[-1]
        terms: list[str] = []
        for term in tokenize(last.resolved_query or last.question):
            if term not in terms:
                terms.append(term)
        return terms[:MAX_TOPIC_TERMS]

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "max_turns": self.max_turns,
            "turns": [t.to_dict() for t in self.turns],
            "slots": dict(self.slots),
            "created_at": self.created_at,
            "last_active_at": self.last_active_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Session":
        session = cls(
            session_id=data["session_id"],
            max_turns=int(data.get("max_turns", 10)),
            slots=dict(data.get("slots", {})),
            created_at=float(data.get("created_at", 0.0)),
            last_active_at=float(data.get("last_active_at", 0.0)),
        )
        for turn_data in data.get("turns", []):
            session.turns.append(Turn.from_dict(turn_data))
        while len(session.turns) > session.max_turns:
            session.turns.popleft()
        return session


def extract_slots(text: str) -> dict:
    """Extract confirmable slots (order id, email, amount, phone) from text."""
    slots: dict = {}
    if not text:
        return slots
    order = _ORDER_RE.search(text)
    if order:
        slots["order_id"] = order.group(1)
    email = _EMAIL_RE.search(text)
    if email:
        slots["email"] = email.group(0)
    amount = _AMOUNT_RE.search(text)
    if amount:
        raw = amount.group(1) or amount.group(2)
        try:
            slots["amount"] = float(raw)
        except (TypeError, ValueError):
            pass
    phone = _PHONE_RE.search(text)
    if phone:
        slots["phone"] = phone.group(1)
    return slots


def is_followup(question: str) -> bool:
    """Heuristic: does this question lean on earlier conversation context?"""
    if not question or not question.strip():
        return False
    lowered = question.strip().lower()
    tokens = tokenize(question)
    if len(tokens) <= 3:
        return True
    for marker in _FOLLOWUP_MARKERS:
        if marker.isascii():
            if re.search(rf"\b{re.escape(marker)}\b", lowered):
                return True
        elif marker in lowered:
            return True
    return False


class MemoryStore:
    """Bounded, expiring store of per-session conversation memory.

    Parameters:
        max_turns_per_session: turns kept per session (oldest dropped).
        max_sessions: global cap; least-recently-used sessions are evicted.
        ttl_seconds: idle sessions older than this expire (None disables).
        clock: zero-argument callable returning epoch seconds.
    """

    def __init__(
        self,
        max_turns_per_session: int = 10,
        max_sessions: int = 1000,
        ttl_seconds: float | None = 1800.0,
        clock: Callable[[], float] | None = None,
    ):
        if max_turns_per_session < 1:
            raise ValueError("max_turns_per_session must be at least 1")
        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1")
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive or None")
        self.max_turns_per_session = max_turns_per_session
        self.max_sessions = max_sessions
        self.ttl_seconds = ttl_seconds
        self._clock = clock or time.time
        self._sessions: "OrderedDict[str, Session]" = OrderedDict()
        self.evicted_count = 0
        self.expired_count = 0

    # -- session lifecycle -------------------------------------------------
    def _now(self) -> float:
        return float(self._clock())

    def _is_expired(self, session: Session, now: float) -> bool:
        return self.ttl_seconds is not None and (now - session.last_active_at) > self.ttl_seconds

    def get_session(self, session_id: str, create: bool = False) -> Session | None:
        now = self._now()
        session = self._sessions.get(session_id)
        if session is not None and self._is_expired(session, now):
            del self._sessions[session_id]
            self.expired_count += 1
            session = None
        if session is None:
            if not create:
                return None
            session = Session(
                session_id=session_id,
                max_turns=self.max_turns_per_session,
                created_at=now,
                last_active_at=now,
            )
            self._sessions[session_id] = session
            self._enforce_capacity()
        else:
            self._sessions.move_to_end(session_id)
        return session

    def _enforce_capacity(self) -> None:
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)
            self.evicted_count += 1

    def expire(self, now: float | None = None) -> int:
        """Remove every idle-expired session; returns how many were removed."""
        moment = self._now() if now is None else float(now)
        doomed = [sid for sid, s in self._sessions.items() if self._is_expired(s, moment)]
        for sid in doomed:
            del self._sessions[sid]
        self.expired_count += len(doomed)
        return len(doomed)

    def clear(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None

    def clear_all(self) -> int:
        count = len(self._sessions)
        self._sessions.clear()
        return count

    def __len__(self) -> int:
        return len(self._sessions)

    def __contains__(self, session_id: str) -> bool:
        return self.get_session(session_id) is not None

    def session_ids(self) -> list[str]:
        self.expire()
        return list(self._sessions.keys())

    # -- turns and slots ---------------------------------------------------
    def add_turn(
        self,
        session_id: str,
        question: str,
        answer_text: str = "",
        category: str = "other",
        resolved_query: str = "",
        slots: dict | None = None,
    ) -> Turn:
        session = self.get_session(session_id, create=True)
        now = self._now()
        merged_slots = extract_slots(question)
        if slots:
            merged_slots.update(slots)
        turn = Turn(
            question=question,
            answer_text=answer_text,
            category=category,
            resolved_query=resolved_query or question,
            slots=dict(merged_slots),
            timestamp=now,
        )
        session.turns.append(turn)
        while len(session.turns) > session.max_turns:
            session.turns.popleft()
        session.slots.update(merged_slots)
        session.last_active_at = now
        self._sessions.move_to_end(session_id)
        return turn

    def set_slot(self, session_id: str, key: str, value) -> None:
        session = self.get_session(session_id, create=True)
        session.slots[key] = value
        session.last_active_at = self._now()

    def get_slots(self, session_id: str) -> dict:
        session = self.get_session(session_id)
        return dict(session.slots) if session else {}

    def recent_turns(self, session_id: str, limit: int | None = None) -> list[Turn]:
        session = self.get_session(session_id)
        if not session:
            return []
        turns = list(session.turns)
        return turns[-limit:] if limit else turns

    # -- context resolution ------------------------------------------------
    def resolve_query(self, session_id: str | None, question: str) -> str:
        """Expand a follow-up question with the session's topic terms.

        Standalone questions are returned unchanged. Follow-ups get the
        previous topic terms prepended so retrieval can match documents
        about the ongoing subject, e.g. after a returns question,
        "那退款呢" becomes "return unused item ... 那退款呢".
        """
        if not session_id or not question or not question.strip():
            return question or ""
        session = self.get_session(session_id)
        if session is None or not session.turns:
            return question
        if not is_followup(question):
            return question
        topic_terms = [t for t in session.topic_terms() if t not in tokenize(question)]
        if not topic_terms:
            return question
        return " ".join(topic_terms) + " " + question

    def context_summary(self, session_id: str) -> dict:
        session = self.get_session(session_id)
        if session is None:
            return {"session_id": session_id, "turns": 0, "topic": "other", "slots": {}}
        return {
            "session_id": session_id,
            "turns": len(session.turns),
            "topic": session.topic,
            "topic_terms": session.topic_terms(),
            "slots": dict(session.slots),
            "last_active_at": session.last_active_at,
        }

    def stats(self) -> dict:
        self.expire()
        return {
            "sessions": len(self._sessions),
            "max_sessions": self.max_sessions,
            "max_turns_per_session": self.max_turns_per_session,
            "ttl_seconds": self.ttl_seconds,
            "total_turns": sum(len(s.turns) for s in self._sessions.values()),
            "evicted_count": self.evicted_count,
            "expired_count": self.expired_count,
        }

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict:
        self.expire()
        return {
            "max_turns_per_session": self.max_turns_per_session,
            "max_sessions": self.max_sessions,
            "ttl_seconds": self.ttl_seconds,
            "sessions": [s.to_dict() for s in self._sessions.values()],
        }

    @classmethod
    def from_dict(cls, data: dict, clock: Callable[[], float] | None = None) -> "MemoryStore":
        store = cls(
            max_turns_per_session=int(data.get("max_turns_per_session", 10)),
            max_sessions=int(data.get("max_sessions", 1000)),
            ttl_seconds=data.get("ttl_seconds", 1800.0),
            clock=clock,
        )
        for session_data in data.get("sessions", []):
            session = Session.from_dict(session_data)
            store._sessions[session.session_id] = session
        store._enforce_capacity()
        return store
