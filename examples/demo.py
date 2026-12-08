"""End-to-end demo with a small fictional e-commerce knowledge base.

Run from the repository root:  python3 examples/demo.py
Everything is local and deterministic; no network calls are made.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_support_agent_kit import Responder, SessionLogger, classify_ticket, ingest_text, stats_from_file

DOCUMENTS = {
    "shipping.md": """# Shipping Policy

Standard shipping takes 3 to 5 business days after your order ships.
Express shipping takes 1 to 2 business days and costs $12.
Every order includes a tracking number sent by email once the parcel leaves our warehouse.
""",
    "returns.md": """# Returns and Exchanges

You can return an unused item within 30 days of delivery for an exchange or store credit.
Start a return from your account page and print the prepaid return label.
Exchanges ship out within 2 business days after we receive the original item.
""",
    "warranty.md": """# Warranty

All electronics include a 1 year warranty covering manufacturing defects.
If a device stops working under warranty, contact support with your order number for a repair or replacement.
Accidental damage is not covered by the standard warranty.
""",
}

QUESTIONS = [
    "How long does standard shipping take?",
    "Can I return an unused item after 20 days?",
    "My device stopped working, is it covered by warranty?",
    "This is terrible, I want a refund of $80 right now!",
    "I have chest pain, what medication dosage should I take?",
    "Do you sell gift wrapping for birthday parties?",
]


def main() -> None:
    chunks = []
    for source, text in DOCUMENTS.items():
        chunks.extend(ingest_text(text, source=source, start_id=len(chunks)))
    print(f"Knowledge base: {len(DOCUMENTS)} documents, {len(chunks)} chunks")

    responder = Responder(chunks)
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "sessions.jsonl"
        logger = SessionLogger(log_path)
        for question in QUESTIONS:
            answer = responder.answer(question)
            logger.log_answer(answer)
            print()
            print(f"Q: {question}")
            print(f"A: {answer.text}")
            print(
                f"   confidence={answer.confidence:.3f} escalate={answer.escalate} "
                f"category={answer.category} priority={answer.priority}"
            )
            if answer.escalation_reasons:
                print(f"   reasons: {', '.join(answer.escalation_reasons)}")

        logger.record_satisfaction(5, question=QUESTIONS[0])
        logger.record_satisfaction(4, question=QUESTIONS[1])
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
