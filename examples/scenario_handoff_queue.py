"""Scenario 5: human handoff queue with SLA states and claiming.

Run: python3 examples/scenario_handoff_queue.py
A fixed clock makes the SLA output reproducible.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_support_agent_kit import HandoffQueue, IncrementalIndex, MemoryStore, Responder


class Clock:
    def __init__(self):
        self.now = 1_700_000_000.0

    def __call__(self):
        return self.now


clock = Clock()
index = IncrementalIndex()
index.add_document("help.md", "# Help\n\nStandard shipping takes 3 to 5 business days. Contact support for account and billing questions.", source="help.md")
queue = HandoffQueue(clock=clock)
agent = Responder.from_index(index, memory=MemoryStore(clock=clock), handoff_queue=queue)

for q in ["This is terrible service, I want a refund of $80 right now!",
          "My lawyer will start a lawsuit in court",
          "Do you sell gift wrapping for birthday parties?"]:
    a = agent.chat("cust-9", q)
    print(f"Q: {q}")
    print(f"   escalate={a.escalate} priority={a.priority} ticket={a.handoff_ticket_id} reasons={a.escalation_reasons}")

clock.now += 400
print("Queue after 400s (service order):")
for row in queue.export():
    print(f"- ticket {row['ticket_id']} priority={row['priority']} intent={row['intent']} "
          f"sla={row['sla_status']} effective_priority={row['effective_priority']:.1f}")
claimed = queue.claim("agent-1")
print(f"agent-1 claimed ticket {claimed.ticket_id}: {claimed.question!r}")
print("Stats:", queue.stats())
