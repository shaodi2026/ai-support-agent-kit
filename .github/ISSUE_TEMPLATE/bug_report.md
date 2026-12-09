---
name: Bug report
about: Something behaves incorrectly (wrong answer, wrong escalation, crash)
title: "[Bug] "
labels: bug
assignees: ""
---

## What happened

Describe the incorrect behaviour. For answer/escalation bugs, include the
question, the relevant help-document text, and the full `Answer` fields
(`text`, `confidence`, `intent`, `intent_confidence`, `escalate`,
`escalation_reasons`) - `answer.to_dict()` is ideal. Please remove any real
customer data (order ids, emails, phone numbers) before posting.

## Expected behaviour

What should have happened, and why (which document sentence supports it, or
why it should have escalated).

## Reproduction

Minimal runnable snippet:

```python
from ai_support_agent_kit import IncrementalIndex, Responder

index = IncrementalIndex()
index.add_document("doc.md", "...", source="doc.md")
agent = Responder.from_index(index)
print(agent.answer("...").to_dict())
```

## Environment

- ai-support-agent-kit version (`ai_support_agent_kit.__version__`):
- Python version:
- OS:
- Installed via: pip / git clone
