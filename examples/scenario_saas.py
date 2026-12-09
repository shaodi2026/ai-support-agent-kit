"""Scenario 2: SaaS support (subscription billing, password, API tokens).

Run: python3 examples/scenario_saas.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_support_agent_kit import HandoffQueue, IncrementalIndex, MemoryStore, Responder

DOCS = {
    "billing.md": "# Billing\n\nYour invoice lists each payment charge per billing cycle. A coupon discount appears on the invoice before tax. To change your payment method, open billing settings and update the card on file.",
    "account.md": "# Account\n\nTo reset your account password, use the login page and verify your email. If you are locked out after five failed login attempts, wait 15 minutes and sign in again.",
    "api.md": "# API access\n\nAPI tokens are created in workspace settings under API access. Each subscription plan includes API tokens per workspace; revoke a token immediately if it leaks.",
}

index = IncrementalIndex()
for doc_id, text in DOCS.items():
    index.add_document(doc_id, text, source=doc_id)
agent = Responder.from_index(index, memory=MemoryStore(), handoff_queue=HandoffQueue())

for q in ["Why was my invoice charged for this payment?",
          "I cannot login to my account, password help please",
          "Where in my account settings do I create API tokens?",
          "My invoice shows a double charge, I will file a chargeback dispute, refund not received"]:
    a = agent.chat("saas-user-7", q)
    print(f"Q: {q}")
    print(f"A: {a.text}")
    print(f"   intent={a.intent} category={a.category} escalate={a.escalate} reasons={a.escalation_reasons}")
