"""Reply drafting: evidence-grounded answers with AI disclosure and escalation."""
from __future__ import annotations

from dataclasses import dataclass, field

from .escalation import check_escalation
from .ingest import Chunk
from .llm import LLMProvider, LocalTemplateLLM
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

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "text": self.text,
            "confidence": self.confidence,
            "escalate": self.escalate,
            "escalation_reasons": list(self.escalation_reasons),
            "category": self.category,
            "priority": self.priority,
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
    """Answer questions from a local knowledge base; escalate instead of guessing."""

    def __init__(
        self,
        chunks: list[Chunk],
        llm: LLMProvider | None = None,
        confidence_threshold: float = 0.08,
        top_k: int = 3,
    ):
        self.retriever = Retriever(chunks)
        self.llm: LLMProvider = llm or LocalTemplateLLM()
        self.confidence_threshold = confidence_threshold
        self.top_k = top_k

    def answer(self, question: str) -> Answer:
        ticket = classify_ticket(question or "")
        if not question or not question.strip():
            return Answer(
                question=question or "",
                text=f"{AI_DISCLOSURE} {CANNOT_CONFIRM}",
                escalate=True,
                escalation_reasons=["empty_input"],
                category=ticket.category,
                priority=ticket.priority,
            )

        # Topic-level escalation (medical / legal / sensitive / refund / sentiment)
        # is checked before drafting so prohibited advice is never generated.
        topic_decision = check_escalation(question)
        hard_reasons = [
            r for r in topic_decision.reasons
            if r.startswith(("medical_topic", "legal_topic"))
        ]
        if hard_reasons:
            return Answer(
                question=question,
                text=f"{AI_DISCLOSURE} {ESCALATION_NOTICE}",
                escalate=True,
                escalation_reasons=topic_decision.reasons,
                category=ticket.category,
                priority=ticket.priority,
            )

        evidence = self.retriever.search(question, top_k=self.top_k)
        confidence = evidence[0].score if evidence else 0.0
        decision = check_escalation(
            question, confidence=confidence, confidence_threshold=self.confidence_threshold
        )

        if not evidence or confidence < self.confidence_threshold:
            reasons = list(decision.reasons)
            if not evidence and "no_evidence" not in reasons:
                reasons.append("no_evidence")
            return Answer(
                question=question,
                text=f"{AI_DISCLOSURE} {CANNOT_CONFIRM}",
                evidence=evidence,
                confidence=confidence,
                escalate=True,
                escalation_reasons=reasons,
                category=ticket.category,
                priority=ticket.priority,
            )

        # Only cite evidence that is both above the floor and reasonably
        # close to the best match, so drafts stay on-topic.
        evidence = [
            r for r in evidence
            if r.score >= max(self.confidence_threshold, confidence * 0.45)
        ]
        draft = self.llm.generate(question, [r.chunk for r in evidence])
        if not draft.strip():
            return Answer(
                question=question,
                text=f"{AI_DISCLOSURE} {CANNOT_CONFIRM}",
                evidence=evidence,
                confidence=confidence,
                escalate=True,
                escalation_reasons=list(decision.reasons) + ["empty_draft"],
                category=ticket.category,
                priority=ticket.priority,
            )

        text = f"{AI_DISCLOSURE} {draft}"
        if decision.escalate:
            text = f"{text} {ESCALATION_NOTICE}"
        return Answer(
            question=question,
            text=text,
            evidence=evidence,
            confidence=confidence,
            escalate=decision.escalate,
            escalation_reasons=list(decision.reasons),
            category=ticket.category,
            priority=ticket.priority,
        )
