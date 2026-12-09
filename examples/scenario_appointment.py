"""Scenario 3: appointment consulting (booking, rescheduling, cancellation).

Run: python3 examples/scenario_appointment.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_support_agent_kit import HandoffQueue, IncrementalIndex, MemoryStore, Responder

DOCS = {
    "booking.md": "# Booking\n\nTo book an appointment, choose a time slot on the booking page and confirm with your email. A confirmation email with the appointment details arrives within 10 minutes of booking.",
    "reschedule.md": "# Rescheduling\n\nYou can reschedule an appointment up to 24 hours before the booked time from your account page. Rescheduling keeps the same service and consultant when a slot is available.",
    "cancel.md": "# Cancellation\n\nCancel an appointment at least 24 hours ahead for a full refund of the booking payment. Late cancellations keep a booking fee of $15 and refund the remaining payment.",
}

index = IncrementalIndex()
for doc_id, text in DOCS.items():
    index.add_document(doc_id, text, source=doc_id)
queue = HandoffQueue()
agent = Responder.from_index(index, memory=MemoryStore(), handoff_queue=queue)

for q in ["How do I book an appointment with my email account?",
          "Can I reschedule my appointment from my account page?",
          "What is the cancellation payment policy if I cancel late?",
          "I have chest pain before my appointment, what medication dosage should I take?"]:
    a = agent.chat("client-3", q)
    print(f"Q: {q}")
    print(f"A: {a.text}")
    print(f"   intent={a.intent} escalate={a.escalate} ticket={a.handoff_ticket_id} reasons={a.escalation_reasons}")
st = queue.stats()
print(f"Queue: waiting={st['waiting']} claimed={st['claimed']} total={st['total']}")
