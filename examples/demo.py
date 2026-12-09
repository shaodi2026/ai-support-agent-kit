"""End-to-end v2 demo: multi-turn memory, handoff queue, incremental index.

Run from the repository root:  python3 examples/demo.py
Everything is local and deterministic (a fixed demo clock drives the
handoff queue SLA math); no network calls are made.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_support_agent_kit import (
    HandoffQueue,
    IncrementalIndex,
    MemoryStore,
    Responder,
    SessionLogger,
    classify_ticket,
    stats_from_file,
)

DOCUMENTS = {
    "shipping.md": """# Shipping Policy

Standard shipping takes 3 to 5 business days after your order ships.
Express shipping takes 1 to 2 business days and costs $12.
Every order includes a tracking number sent by email once the parcel leaves our warehouse.
""",
    "returns.md": """# Returns and Exchanges

You can return an unused item within 30 days of delivery for an exchange or store credit.
Start a return from your account page and print the prepaid return label.
Refunds for returned items are issued to the original payment method within 5 business days.
""",
    "warranty.md": """# Warranty

All electronics include a 1 year warranty covering manufacturing defects.
If a device stops working under warranty, contact support with your order number for a repair or replacement.
Accidental damage is not covered by the standard warranty.
""",
}

UPDATED_SHIPPING = """# Shipping Policy

Standard shipping takes 4 to 6 business days after your order ships.
Express shipping takes 1 to 2 business days and costs $12.
Every order includes a tracking number sent by email once the parcel leaves our warehouse.
"""

CONVERSATION = [
    "How long does standard shipping take?",
    "What about express?",
    "Can I return an unused item for an exchange?",
    "What about a refund for order ORD-12345?",
    "This is terrible, I want a refund of $80 right now!",
    "I have chest pain, what medication dosage should I take?",
    "Do you sell gift wrapping for birthday parties?",
]


class DemoClock:
    """Fixed clock so queue wait/SLA output is reproducible."""

    def __init__(self, start=1_700_000_000.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def main() -> None:
    clock = DemoClock()
    index = IncrementalIndex()
    for source, text in DOCUMENTS.items():
        index.add_document(source, text, source=source)
    print(f"Knowledge base: {len(index)} documents, {index.chunk_count} chunks "
          f"(incremental index, {index.term_count} terms)")

    memory = MemoryStore(clock=clock)
    queue = HandoffQueue(clock=clock)
    agent = Responder.from_index(index, memory=memory, handoff_queue=queue)

    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "sessions.jsonl"
        logger = SessionLogger(log_path)

        print()
        print("Multi-turn conversation (session demo-1):")
        for question in CONVERSATION:
            answer = agent.chat("demo-1", question)
            logger.log_answer(answer)
            print()
            print(f"Q: {question}")
            if answer.resolved_query != question:
                print(f"   resolved_query: {answer.resolved_query}")
            print(f"A: {answer.text}")
            print(
                f"   confidence={answer.confidence:.3f} intent={answer.intent} "
                f"intent_confidence={answer.intent_confidence:.3f} "
                f"escalate={answer.escalate} category={answer.category} "
                f"priority={answer.priority}"
            )
            if answer.escalation_reasons:
                print(f"   reasons: {', '.join(answer.escalation_reasons)}")
            if answer.handoff_ticket_id is not None:
                print(f"   handoff_ticket: {answer.handoff_ticket_id}")

        print()
        print(f"Session slots: {memory.get_slots('demo-1')}")

        clock.advance(400)
        print()
        print("Handoff queue after 400s (service order):")
        for row in queue.export():
            print(f"- ticket {row['ticket_id']} priority={row['priority']} "
                  f"intent={row['intent']} wait={row['wait_seconds']:.0f}s "
                  f"sla={row['sla_status']} effective_priority={row['effective_priority']:.1f}")
        claimed = queue.claim("agent-1")
        print(f"agent-1 claimed ticket {claimed.ticket_id} ({claimed.question!r})")
        stats = queue.stats()
        print(f"Queue stats: waiting={stats['waiting']} claimed={stats['claimed']} "
              f"breached={stats['breached']} at_risk={stats['at_risk']}")

        print()
        print("Incremental index update (shipping policy changes):")
        touched = agent.update_document("shipping.md", UPDATED_SHIPPING)
        print(f"update touched {touched} chunk(s); corpus still {index.chunk_count} chunks")
        answer = agent.answer("How long does standard shipping take?")
        logger.log_answer(answer)
        print(f"Q: How long does standard shipping take?")
        print(f"A: {answer.text}")

        logger.record_satisfaction(5, question=CONVERSATION[0])
        logger.record_satisfaction(4, question=CONVERSATION[2])
        print()
        print("Ticket classification examples:")
        for text in [
            "Urgent: my package tracking shows lost, order is $650",
            "How do I change my account password?",
            "My invoice shows a double charge",
        ]:
            ticket = classify_ticket(text)
            print(f"- {text!r} -> category={ticket.category} priority={ticket.priority}")

        stats = stats_from_file(log_path)
        print()
        print("Session stats:")
        print(f"- total_interactions: {stats['total_interactions']}")
        print(f"- auto_resolution_rate: {stats['auto_resolution_rate']}")
        print(f"- escalation_rate: {stats['escalation_rate']}")
        print(f"- category_distribution: {stats['category_distribution']}")
        print(f"- average_confidence: {stats['average_confidence']}")
        print(f"- average_satisfaction: {stats['average_satisfaction']} ({stats['satisfaction_count']} ratings)")


if __name__ == "__main__":
    main()
