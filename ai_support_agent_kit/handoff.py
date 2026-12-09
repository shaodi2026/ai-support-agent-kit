"""Human handoff queue: prioritized, SLA-tracked, claimable tickets.

Conversations that must reach a human (low intent confidence, sensitive
intents, low retrieval confidence, escalation rules) are enqueued as
:class:`HandoffTicket` records. The queue orders waiting tickets by an
effective priority that combines the ticket's priority level, sensitive and
low-confidence bonuses, and waiting-time aging, so older tickets steadily
rise instead of starving. Each priority level carries an SLA budget; tickets
report ``ok`` / ``at_risk`` / ``breached`` against it.

Agents ``claim`` the next ticket (or a specific one) which removes it from
the waiting pool exactly once, preventing duplicate handling. The queue can
be exported to plain dicts / JSON for dashboards or persistence. The clock
is injectable for deterministic tests.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

PRIORITY_BASE = {"urgent": 100.0, "high": 70.0, "normal": 40.0, "low": 10.0}
PRIORITY_SLA_SECONDS = {"urgent": 300.0, "high": 900.0, "normal": 3600.0, "low": 14400.0}
SENSITIVE_BONUS = 20.0
LOW_CONFIDENCE_BONUS = 10.0
AGING_PER_MINUTE = 0.5
AGING_CAP = 30.0
AT_RISK_FRACTION = 0.8

STATUS_WAITING = "waiting"
STATUS_CLAIMED = "claimed"
STATUS_RESOLVED = "resolved"


class HandoffError(Exception):
    """Raised for invalid queue operations (double claim, unknown ticket)."""


@dataclass
class HandoffTicket:
    ticket_id: int
    question: str
    intent: str = "general"
    intent_confidence: float = 0.0
    priority: str = "normal"
    reasons: list = field(default_factory=list)
    session_id: str | None = None
    category: str = "other"
    sensitive: bool = False
    status: str = STATUS_WAITING
    created_at: float = 0.0
    claimed_by: str | None = None
    claimed_at: float | None = None
    resolved_at: float | None = None
    seq: int = 0

    @property
    def sla_seconds(self) -> float:
        return PRIORITY_SLA_SECONDS.get(self.priority, PRIORITY_SLA_SECONDS["normal"])

    @property
    def sla_deadline(self) -> float:
        return self.created_at + self.sla_seconds

    def wait_seconds(self, now: float) -> float:
        end = self.claimed_at if self.claimed_at is not None else now
        return max(0.0, end - self.created_at)

    def sla_status(self, now: float) -> str:
        elapsed = self.wait_seconds(now)
        if elapsed >= self.sla_seconds:
            return "breached"
        if elapsed >= self.sla_seconds * AT_RISK_FRACTION:
            return "at_risk"
        return "ok"

    def effective_priority(self, now: float) -> float:
        """Priority score used for queue ordering; higher is served first."""
        base = PRIORITY_BASE.get(self.priority, PRIORITY_BASE["normal"])
        bonus = SENSITIVE_BONUS if self.sensitive else 0.0
        bonus += LOW_CONFIDENCE_BONUS * max(0.0, 1.0 - self.intent_confidence)
        aging = min(AGING_CAP, AGING_PER_MINUTE * (max(0.0, now - self.created_at) / 60.0))
        return round(base + bonus + aging, 6)

    def sort_key(self, now: float) -> tuple:
        """Ordering key: effective priority desc, then FIFO by creation."""
        return (-self.effective_priority(now), self.created_at, self.seq)

    def to_dict(self, now: float | None = None) -> dict:
        data = {
            "ticket_id": self.ticket_id,
            "question": self.question,
            "intent": self.intent,
            "intent_confidence": self.intent_confidence,
            "priority": self.priority,
            "reasons": list(self.reasons),
            "session_id": self.session_id,
            "category": self.category,
            "sensitive": self.sensitive,
            "status": self.status,
            "created_at": self.created_at,
            "claimed_by": self.claimed_by,
            "claimed_at": self.claimed_at,
            "resolved_at": self.resolved_at,
            "sla_seconds": self.sla_seconds,
            "sla_deadline": self.sla_deadline,
        }
        if now is not None:
            data["wait_seconds"] = round(self.wait_seconds(now), 3)
            data["sla_status"] = self.sla_status(now)
            data["effective_priority"] = self.effective_priority(now)
        return data


class HandoffQueue:
    """Priority queue of conversations waiting for a human agent."""

    def __init__(self, clock: Callable[[], float] | None = None, dedupe: bool = True):
        self._clock = clock or time.time
        self.dedupe = dedupe
        self._tickets: dict[int, HandoffTicket] = {}
        self._next_id = 1
        self._seq = 0

    def _now(self) -> float:
        return float(self._clock())

    # -- enqueue -----------------------------------------------------------
    def enqueue(
        self,
        question: str,
        intent: str = "general",
        intent_confidence: float = 0.0,
        priority: str = "normal",
        reasons: Iterable[str] | None = None,
        session_id: str | None = None,
        category: str = "other",
        sensitive: bool = False,
    ) -> HandoffTicket:
        """Add a ticket; with dedupe on, an identical waiting ticket is reused."""
        if priority not in PRIORITY_BASE:
            raise ValueError(f"unknown priority: {priority!r}")
        if self.dedupe:
            normalized = " ".join((question or "").lower().split())
            for ticket in self._tickets.values():
                if (
                    ticket.status == STATUS_WAITING
                    and ticket.session_id == session_id
                    and " ".join(ticket.question.lower().split()) == normalized
                ):
                    return ticket
        self._seq += 1
        ticket = HandoffTicket(
            ticket_id=self._next_id,
            question=question,
            intent=intent,
            intent_confidence=float(intent_confidence),
            priority=priority,
            reasons=list(reasons or []),
            session_id=session_id,
            category=category,
            sensitive=bool(sensitive),
            created_at=self._now(),
            seq=self._seq,
        )
        self._tickets[ticket.ticket_id] = ticket
        self._next_id += 1
        return ticket

    # -- ordering / inspection ---------------------------------------------
    def waiting(self, now: float | None = None) -> list[HandoffTicket]:
        """Waiting tickets in service order (the order claim() serves them)."""
        moment = self._now() if now is None else float(now)
        pool = [t for t in self._tickets.values() if t.status == STATUS_WAITING]
        return sorted(pool, key=lambda t: t.sort_key(moment))

    def peek(self, n: int = 1, now: float | None = None) -> list[HandoffTicket]:
        if n < 1:
            raise ValueError("n must be at least 1")
        return self.waiting(now=now)[:n]

    def get(self, ticket_id: int) -> HandoffTicket:
        ticket = self._tickets.get(ticket_id)
        if ticket is None:
            raise HandoffError(f"unknown ticket id: {ticket_id}")
        return ticket

    def __len__(self) -> int:
        return sum(1 for t in self._tickets.values() if t.status == STATUS_WAITING)

    def __contains__(self, ticket_id: int) -> bool:
        return ticket_id in self._tickets

    # -- claim / resolve -----------------------------------------------------
    def claim(self, agent_id: str) -> HandoffTicket | None:
        """Claim the highest-priority waiting ticket for ``agent_id``.

        Returns None when the queue is empty. A claimed ticket leaves the
        waiting pool immediately, so two agents can never take the same one.
        """
        if not agent_id:
            raise ValueError("agent_id must not be empty")
        pool = self.waiting()
        if not pool:
            return None
        return self._claim(pool[0], agent_id)

    def claim_ticket(self, ticket_id: int, agent_id: str) -> HandoffTicket:
        if not agent_id:
            raise ValueError("agent_id must not be empty")
        ticket = self.get(ticket_id)
        if ticket.status != STATUS_WAITING:
            raise HandoffError(
                f"ticket {ticket_id} is {ticket.status}, not waiting "
                f"(claimed_by={ticket.claimed_by!r})"
            )
        return self._claim(ticket, agent_id)

    def _claim(self, ticket: HandoffTicket, agent_id: str) -> HandoffTicket:
        ticket.status = STATUS_CLAIMED
        ticket.claimed_by = agent_id
        ticket.claimed_at = self._now()
        return ticket

    def resolve(self, ticket_id: int) -> HandoffTicket:
        ticket = self.get(ticket_id)
        if ticket.status == STATUS_RESOLVED:
            raise HandoffError(f"ticket {ticket_id} is already resolved")
        ticket.status = STATUS_RESOLVED
        ticket.resolved_at = self._now()
        return ticket

    def requeue(self, ticket_id: int) -> HandoffTicket:
        """Return a claimed ticket to the waiting pool, keeping its age."""
        ticket = self.get(ticket_id)
        if ticket.status != STATUS_CLAIMED:
            raise HandoffError(f"ticket {ticket_id} is {ticket.status}, not claimed")
        ticket.status = STATUS_WAITING
        ticket.claimed_by = None
        ticket.claimed_at = None
        return ticket

    # -- export / stats ------------------------------------------------------
    def export(self, now: float | None = None, include_finished: bool = False) -> list[dict]:
        """Waiting tickets (service order) as plain dicts with SLA fields."""
        moment = self._now() if now is None else float(now)
        tickets = self.waiting(now=moment)
        if include_finished:
            finished = [t for t in self._tickets.values() if t.status != STATUS_WAITING]
            tickets = tickets + sorted(finished, key=lambda t: (t.created_at, t.seq))
        return [t.to_dict(now=moment) for t in tickets]

    def export_json(self, now: float | None = None, include_finished: bool = False) -> str:
        return json.dumps(self.export(now=now, include_finished=include_finished),
                          ensure_ascii=False, indent=2)

    def stats(self, now: float | None = None) -> dict:
        moment = self._now() if now is None else float(now)
        waiting = self.waiting(now=moment)
        claimed = [t for t in self._tickets.values() if t.status == STATUS_CLAIMED]
        resolved = [t for t in self._tickets.values() if t.status == STATUS_RESOLVED]
        waits = [t.wait_seconds(moment) for t in waiting]
        return {
            "waiting": len(waiting),
            "claimed": len(claimed),
            "resolved": len(resolved),
            "total": len(self._tickets),
            "breached": sum(1 for t in waiting if t.sla_status(moment) == "breached"),
            "at_risk": sum(1 for t in waiting if t.sla_status(moment) == "at_risk"),
            "oldest_wait_seconds": round(max(waits), 3) if waits else 0.0,
            "average_wait_seconds": round(sum(waits) / len(waits), 3) if waits else 0.0,
            "next_ticket_id": waiting[0].ticket_id if waiting else None,
        }
