"""ai-support-agent-kit: a local-first AI customer-support agent.

Zero dependencies, no network calls. v2 adds multi-turn session memory,
intent confidence with a human handoff queue, and an incremental
knowledge-base index. See README.md for the LLM integration path and the
compliance notes (AI disclosure, human escalation).
"""
from .analytics import SessionLogger, compute_stats, stats_from_file
from .escalation import EscalationDecision, check_escalation
from .handoff import HandoffError, HandoffQueue, HandoffTicket
from .index import IncrementalIndex
from .ingest import Chunk, ingest_directory, ingest_file, ingest_text
from .intent import (
    DEFAULT_INTENT_THRESHOLD,
    SENSITIVE_INTENTS,
    HandoffDecision,
    IntentResult,
    classify_intent,
    decide_handoff,
)
from .llm import LLMProvider, LocalTemplateLLM
from .memory import MemoryStore, Session, Turn, extract_slots, is_followup
from .responder import AI_DISCLOSURE, Answer, Responder
from .retrieval import RetrievalResult, Retriever
from .tickets import TicketClassification, classify_ticket

__version__ = "2.0.0"

__all__ = [
    "AI_DISCLOSURE",
    "DEFAULT_INTENT_THRESHOLD",
    "SENSITIVE_INTENTS",
    "Answer",
    "Chunk",
    "EscalationDecision",
    "HandoffDecision",
    "HandoffError",
    "HandoffQueue",
    "HandoffTicket",
    "IncrementalIndex",
    "IntentResult",
    "LLMProvider",
    "LocalTemplateLLM",
    "MemoryStore",
    "Responder",
    "RetrievalResult",
    "Retriever",
    "Session",
    "SessionLogger",
    "TicketClassification",
    "Turn",
    "__version__",
    "check_escalation",
    "classify_intent",
    "classify_ticket",
    "compute_stats",
    "decide_handoff",
    "extract_slots",
    "ingest_directory",
    "ingest_file",
    "ingest_text",
    "is_followup",
    "stats_from_file",
]
