"""ai-support-agent-kit: a local-first AI customer-support agent.

Zero dependencies, no network calls. See README.md for the LLM integration
path and the compliance notes (AI disclosure, human escalation).
"""
from .analytics import SessionLogger, compute_stats, stats_from_file
from .escalation import EscalationDecision, check_escalation
from .ingest import Chunk, ingest_directory, ingest_file, ingest_text
from .llm import LLMProvider, LocalTemplateLLM
from .responder import AI_DISCLOSURE, Answer, Responder
from .retrieval import RetrievalResult, Retriever
from .tickets import TicketClassification, classify_ticket

__version__ = "0.1.0"

__all__ = [
    "AI_DISCLOSURE",
    "Answer",
    "Chunk",
    "EscalationDecision",
    "LLMProvider",
    "LocalTemplateLLM",
    "Responder",
    "RetrievalResult",
    "Retriever",
    "SessionLogger",
    "TicketClassification",
    "__version__",
    "check_escalation",
    "classify_ticket",
    "compute_stats",
    "ingest_directory",
    "ingest_file",
    "ingest_text",
    "stats_from_file",
]
