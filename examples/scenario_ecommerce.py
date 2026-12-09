"""Scenario 1: e-commerce after-sales (shipping, exchange, refund handoff).

Run: python3 examples/scenario_ecommerce.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_support_agent_kit import HandoffQueue, IncrementalIndex, MemoryStore, Responder

DOCS = {
    "shipping.md": "# Shipping\n\nStandard shipping takes 3 to 5 business days after your order ships. Express shipping takes 1 to 2 business days and costs $12. Every order includes a tracking number by email.",
    "returns.md": "# Returns\n\nYou can return an unused item within 30 days of delivery for an exchange or store credit. Start a return from your account page and print the prepaid return label. Refunds go to the original payment method within 5 business days.",
}

index = IncrementalIndex()
for doc_id, text in DOCS.items():
    index.add_document(doc_id, text, source=doc_id)
queue = HandoffQueue()
agent = Responder.from_index(index, memory=MemoryStore(), handoff_queue=queue)

for q in ["How long does standard shipping take?",
          "What about express?",
          "Can I return an unused item for an exchange?",
          "What about a refund for order ORD-12345? The refund not received"]:
    a = agent.chat("shopper-1", q)
    print(f"Q: {q}")
    print(f"A: {a.text}")
    print(f"   intent={a.intent} escalate={a.escalate} ticket={a.handoff_ticket_id} reasons={a.escalation_reasons}")
st = queue.stats()
print(f"Queue: waiting={st['waiting']} claimed={st['claimed']} total={st['total']}")
