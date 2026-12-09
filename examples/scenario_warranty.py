"""Scenario 4: warranty and repair triage.

Run: python3 examples/scenario_warranty.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_support_agent_kit import IncrementalIndex, Responder, classify_ticket

DOCS = {
    "warranty.md": "# Warranty\n\nAll electronics include a 1 year warranty covering manufacturing defects. If a device stops working under warranty, contact support with your order number for a repair or replacement. Accidental damage is not covered by the standard warranty.",
    "repair.md": "# Repair\n\nWarranty repair takes 7 to 10 business days after the device arrives at the repair center. Keep the repair tracking number from your confirmation email to check repair status.",
}

index = IncrementalIndex()
for doc_id, text in DOCS.items():
    index.add_document(doc_id, text, source=doc_id)
agent = Responder.from_index(index)

for q in ["My device is broken and stopped working, is repair covered by warranty?",
          "How long does warranty repair take after the device arrives?"]:
    a = agent.answer(q)
    print(f"Q: {q}")
    print(f"A: {a.text}")
    print(f"   intent={a.intent} category={a.category} priority={a.priority} escalate={a.escalate}")

for text in ["Urgent: device broken, order is $650, repair needed today",
             "How do I check repair status?"]:
    t = classify_ticket(text)
    print(f"Ticket: {text!r} -> category={t.category} priority={t.priority}")
