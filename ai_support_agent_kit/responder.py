"""Reply drafting: evidence-grounded answers with AI disclosure and escalation.

v2 adds three optional layers on top of the v1 pipeline, all backward
compatible: multi-turn session memory (follow-up questions are expanded
with the session topic before retrieval), intent classification with a
confidence threshold, and a human handoff queue that receives every
escalated conversation as a claimable, SLA-tracked ticket. The responder
can also search an :class:`IncrementalIndex` so knowledge-base updates
take effect without rebuilding the retriever.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .escalation import check_escalation
from .handoff import HandoffQueue
from .index import IncrementalIndex
from .ingest import Chunk
from .intent import DEFAULT_INTENT_THRESHOLD, IntentResult, classify_intent, decide_handoff
from .llm import LLMProvider, LocalTemplateLLM
from .memory import MemoryStore
from .retrieval import RetrievalResult, Retriever
from .tickets import classify_ticket

AI_DISCLOSURE = (
    "Hello, I am an AI assistant. I can help with common questions, "
    "and I will connect you with a human agent when needed."
)
CANNOT_CONFIRM = (
    "I cannot confirm the answer to that from our help documents, "
    "so I am escalating this to a human agent who can help you directly."
)
ESCALATION_NOTICE = (
    "I am escalating this conversation to a human agent who will follow up with you."
)

_PRIORITY_RANK = {"low": 0, "normal": 1, "high": 2, "urgent": 3}


@dataclass
class Answer:
    question: str
    text: str
    evidence: list[RetrievalResult] = field(default_factory=list)
    confidence: float = 0.0
    escalate: bool = False
    escalation_reasons: list[str] = field(default_factory=list)
    category: str = "other"
    priority: str = "normal"
    # v2 fields (defaulted so v1 construction keeps working)
    intent: str = "general"
    intent_confidence: float = 0.0
    session_id: str | None = None
    resolved_query: str = ""
    handoff_ticket_id: int | None = None

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "text": self.text,
            "confidence": self.confidence,
            "escalate": self.escalate,
            "escalation_reasons": list(self.escalation_reasons),
            "category": self.category,
            "priority": self.priority,
            "intent": self.intent,
            "intent_confidence": self.intent_confidence,
            "session_id": self.session_id,
            "resolved_query": self.resolved_query,
            "handoff_ticket_id": self.handoff_ticket_id,
            "evidence": [
                {
                    "source": r.chunk.source,
                    "chunk_id": r.chunk.chunk_id,
                    "title": r.chunk.title,
                    "score": r.score,
                }
                for r in self.evidence
            ],
        }


class Responder:
    """Answer questions from a local knowledge base; escalate instead of guessing.

    Optional v2 wiring:
        memory: a MemoryStore enabling multi-turn context per session_id.
        handoff_queue: a HandoffQueue receiving every escalated answer.
        intent_threshold: intent confidence below this forces handoff.
        index: an IncrementalIndex to search instead of a fixed Retriever.
    """

    def __init__(
        self,
        chunks: list[Chunk] | None = None,
        llm: LLMProvider | None = None,
        confidence_threshold: float = 0.08,
        top_k: int = 3,
        memory: MemoryStore | None = None,
        handoff_queue: HandoffQueue | None = None,
        intent_threshold: float = DEFAULT_INTENT_THRESHOLD,
        index: IncrementalIndex | None = None,
    ):
        if not 0.0 <= intent_threshold <= 1.0:
            raise ValueError("intent_threshold must be between 0 and 1")
        self.index = index
        if index is not None:
            self.retriever = index
        else:
            self.retriever = Retriever(list(chunks or []))
        self.llm: LLMProvider = llm or LocalTemplateLLM()
        self.confidence_threshold = confidence_threshold
        self.top_k = top_k
        self.memory = memory
        self.handoff_queue = handoff_queue
        self.intent_threshold = intent_threshold

    @classmethod
    def from_index(cls, index: IncrementalIndex, **kwargs) -> "Responder":
        return cls(index=index, **kwargs)

    def add_document(self, doc_id: str, text: str, **kwargs) -> int:
        """Add a document to the incremental index (requires index=...)."""
        if self.index is None:
            raise RuntimeError("add_document requires a Responder built with index=...")
        return self.index.add_document(doc_id, text, **kwargs)

    def update_document(self, doc_id: str, text: str, **kwargs) -> int:
        if self.index is None:
            raise RuntimeError("update_document requires a Responder built with index=...")
        return self.index.update_document(doc_id, text, **kwargs)

    def remove_document(self, doc_id: str) -> int:
        if self.index is None:
            raise RuntimeError("remove_document requires a Responder built with index=...")
        return self.index.remove_document(doc_id)

    def chat(self, session_id: str, question: str) -> Answer:
        """Answer within a multi-turn session (requires memory for context)."""
        return self.answer(question, session_id=session_id)

    # -- internals -----------------------------------------------------------
    def _finalize(
        self,
        answer: Answer,
        session_id: str | None,
        resolved_query: str,
        intent: IntentResult,
    ) -> Answer:
        answer.intent = intent.intent
        answer.intent_confidence = intent.confidence
        answer.session_id = session_id
        answer.resolved_query = resolved_query
        if self.memory is not None and session_id:
            self.memory.add_turn(
                session_id,
                answer.question,
                answer_text=answer.text,
                category=answer.category,
                resolved_query=resolved_query,
            )
        if answer.escalate and self.handoff_queue is not None:
            priority = answer.priority
            if intent.sensitive and _PRIORITY_RANK.get(priority, 1) < _PRIORITY_RANK["high"]:
                priority = "high"
            ticket = self.handoff_queue.enqueue(
                question=answer.question,
                intent=intent.intent,
                intent_confidence=intent.confidence,
                priority=priority,
                reasons=answer.escalation_reasons,
                session_id=session_id,
                category=answer.category,
                sensitive=intent.sensitive,
            )
            answer.handoff_ticket_id = ticket.ticket_id
        return answer

    @staticmethod
    def _merge_reasons(base: list[str], extra: list[str]) -> list[str]:
        merged = list(base)
        has_low_confidence = any(r.startswith("low_confidence") for r in merged)
        for reason in extra:
            if reason.startswith("low_retrieval_confidence") and has_low_confidence:
                continue
            if reason not in merged:
                merged.append(reason)
        return merged

    # -- main entry point ------------------------------------------------------
    def answer(self, question: str, session_id: str | None = None) -> Answer:
        ticket = classify_ticket(question or "")
        if not question or not question.strip():
            answer = Answer(
                question=question or "",
                text=f"{AI_DISCLOSURE} {CANNOT_CONFIRM}",
                escalate=True,
                escalation_reasons=["empty_input"],
                category=ticket.category,
                priority=ticket.priority,
            )
            return self._finalize(answer, session_id, question or "", classify_intent(""))

        resolved = (
            self.memory.resolve_query(session_id, question)
            if self.memory is not None and session_id
            else question
        )
        if resolved != question:
            ticket = classify_ticket(resolved)
        intent = classify_intent(resolved)

        # Topic-level escalation (medical / legal / sensitive / refund / sentiment)
        # is checked before drafting so prohibited advice is never generated.
        topic_decision = check_escalation(resolved)
        hard_reasons = [
            r for r in topic_decision.reasons
            if r.startswith(("medical_topic", "legal_topic"))
        ]
        if hard_reasons:
            reasons = self._merge_reasons(
                topic_decision.reasons,
                decide_handoff(intent, self.intent_threshold).reasons,
            )
            answer = Answer(
                question=question,
                text=f"{AI_DISCLOSURE} {ESCALATION_NOTICE}",
                escalate=True,
                escalation_reasons=reasons,
                category=ticket.category,
                priority=ticket.priority,
            )
            return self._finalize(answer, session_id, resolved, intent)

        evidence = self.retriever.search(resolved, top_k=self.top_k)
        confidence = evidence[0].score if evidence else 0.0
        decision = check_escalation(
            resolved, confidence=confidence, confidence_threshold=self.confidence_threshold
        )
        handoff = decide_handoff(
            intent,
            threshold=self.intent_threshold,
            retrieval_confidence=confidence,
            retrieval_threshold=self.confidence_threshold,
        )
        escalate = decision.escalate or handoff.handoff
        reasons = self._merge_reasons(decision.reasons, handoff.reasons)

        if not evidence or confidence < self.confidence_threshold:
            if not evidence and "no_evidence" not in reasons:
                reasons.append("no_evidence")
            answer = Answer(
                question=question,
                text=f"{AI_DISCLOSURE} {CANNOT_CONFIRM}",
                evidence=evidence,
                confidence=confidence,
                escalate=True,
                escalation_reasons=reasons,
                category=ticket.category,
                priority=ticket.priority,
            )
            return self._finalize(answer, session_id, resolved, intent)

        # Only cite evidence that is both above the floor and reasonably
        # close to the best match, so drafts stay on-topic.
        evidence = [
            r for r in evidence
            if r.score >= max(self.confidence_threshold, confidence * 0.6)
        ]
        draft = self.llm.generate(resolved, [r.chunk for r in evidence])
        if not draft.strip():
            answer = Answer(
                question=question,
                text=f"{AI_DISCLOSURE} {CANNOT_CONFIRM}",
                evidence=evidence,
                confidence=confidence,
                escalate=True,
                escalation_reasons=reasons + ["empty_draft"],
                category=ticket.category,
                priority=ticket.priority,
            )
            return self._finalize(answer, session_id, resolved, intent)

        text = f"{AI_DISCLOSURE} {draft}"
        if escalate:
            text = f"{text} {ESCALATION_NOTICE}"
        answer = Answer(
            question=question,
            text=text,
            evidence=evidence,
            confidence=confidence,
            escalate=escalate,
            escalation_reasons=reasons,
            category=ticket.category,
            priority=ticket.priority,
        )
        return self._finalize(answer, session_id, resolved, intent)
