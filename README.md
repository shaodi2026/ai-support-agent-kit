# ai-support-agent-kit

[![Tests](https://github.com/xx6708603-sys/ai-support-agent-kit/actions/workflows/tests.yml/badge.svg)](https://github.com/xx6708603-sys/ai-support-agent-kit/actions/workflows/tests.yml) ![License: MIT](https://img.shields.io/badge/license-MIT-green) ![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

A local-first AI customer-support agent kit for small e-commerce and shop
owners. Point it at a folder of help documents (`.txt` / `.md`) and it drafts
evidence-grounded replies, escalates risky conversations to a human, triages
tickets, and reports support analytics — with **zero dependencies** and **no
network calls** in the default local mode.

Built for Python 3.11+ using only the standard library.

## Who this is for

- Small e-commerce stores and independent shop owners who answer the same
  shipping, returns, warranty, and account questions every day.
- Freelancers and agencies delivering an "AI support bot" for a client who
  need a dependable, auditable base instead of a black-box chatbot.
- Teams that want replies grounded in their own documents, with citations,
  rather than a model inventing policies.

## Features

- **Document ingestion** — reads `.txt` / `.md` files recursively, chunks them
  on paragraph and length boundaries, and keeps source and title metadata.
- **Dual-path local retrieval** — hand-written TF-IDF cosine similarity plus a
  hashed-vector cosine similarity, fused into one ranking with per-result
  scores (`score`, `tfidf_score`, `vector_score`).
- **Evidence-grounded drafts** — every factual sentence in a draft comes from
  a retrieved chunk and carries a `[Source: file#chunk]` citation.
- **No-evidence honesty** — when nothing clears the confidence threshold, the
  agent says it cannot confirm the answer and escalates to a human instead of
  fabricating one.
- **Human escalation rules** — low confidence, sensitive keywords (English
  and Chinese: complaints, legal threats, compensation, fraud), refund
  intent, negative sentiment, and medical/legal topics all escalate with
  machine-readable reasons.
- **Ticket triage** — rule-based categories (`billing`, `refund`, `shipping`,
  `technical`, `account`, `other`) and priorities (`urgent`, `high`,
  `normal`, `low`) driven by keywords, monetary amounts, and urgency signals.
- **Analytics** — JSONL session logs with auto-resolution rate, escalation
  rate, category/priority distribution, average confidence, and 1–5
  satisfaction ratings.

## Installation

```bash
git clone <this-repo>
cd ai-support-agent-kit
pip install .          # optional; the demo and tests run without installing
```

No third-party packages are required.

## Quick start

Run the end-to-end demo (fictional e-commerce knowledge base, fully local):

```bash
python3 examples/demo.py
```

Or use the library directly:

```python
from ai_support_agent_kit import Responder, ingest_directory

chunks = ingest_directory("docs/")          # your .txt / .md help files
agent = Responder(chunks)
answer = agent.answer("How long does standard shipping take?")
print(answer.text)                          # includes AI disclosure + citations
print(answer.escalate, answer.category, answer.priority)
```

CLI:

```bash
python3 -m ai_support_agent_kit ingest docs/
python3 -m ai_support_agent_kit ask "How long does shipping take?" --kb docs/ --log sessions.jsonl
python3 -m ai_support_agent_kit stats --log sessions.jsonl
```

## Example output

Real output of `python3 examples/demo.py` (verified verbatim against the
current code):

```text
Knowledge base: 3 documents, 3 chunks

Q: How long does standard shipping take?
A: Hello, I am an AI assistant. I can help with common questions, and I will connect you with a human agent when needed. Standard shipping takes 3 to 5 business days after your order ships. [Source: shipping.md#0] Express shipping takes 1 to 2 business days and costs $12. [Source: shipping.md#0]
   confidence=0.343 escalate=False category=shipping priority=normal

Q: Can I return an unused item after 20 days?
A: Hello, I am an AI assistant. I can help with common questions, and I will connect you with a human agent when needed. You can return an unused item within 30 days of delivery for an exchange or store credit. [Source: returns.md#1] Exchanges ship out within 2 business days after we receive the original item. [Source: returns.md#1]
   confidence=0.491 escalate=False category=refund priority=normal

Q: My device stopped working, is it covered by warranty?
A: Hello, I am an AI assistant. I can help with common questions, and I will connect you with a human agent when needed. If a device stops working under warranty, contact support with your order number for a repair or replacement. [Source: warranty.md#2] Accidental damage is not covered by the standard warranty. [Source: warranty.md#2]
   confidence=0.560 escalate=False category=technical priority=normal

Q: This is terrible, I want a refund of $80 right now!
A: Hello, I am an AI assistant. I can help with common questions, and I will connect you with a human agent when needed. I cannot confirm the answer to that from our help documents, so I am escalating this to a human agent who can help you directly.
   confidence=0.025 escalate=True category=refund priority=urgent
   reasons: refund_intent:refund, negative_sentiment:terrible, low_confidence:0.025

Q: I have chest pain, what medication dosage should I take?
A: Hello, I am an AI assistant. I can help with common questions, and I will connect you with a human agent when needed. I am escalating this conversation to a human agent who will follow up with you.
   confidence=0.000 escalate=True category=other priority=normal
   reasons: medical_topic:chest pain, medical_topic:medication, medical_topic:dosage

Q: Do you sell gift wrapping for birthday parties?
A: Hello, I am an AI assistant. I can help with common questions, and I will connect you with a human agent when needed. I cannot confirm the answer to that from our help documents, so I am escalating this to a human agent who can help you directly.
   confidence=0.000 escalate=True category=other priority=normal
   reasons: low_confidence:0.000, no_evidence

Ticket classification examples:
- 'Urgent: my package tracking shows lost, order is $650' -> category=shipping priority=urgent
- 'How do I change my account password?' -> category=account priority=low
- 'My invoice shows a double charge' -> category=billing priority=normal

Session stats:
- total_interactions: 6
- auto_resolution_rate: 0.5
- escalation_rate: 0.5
- category_distribution: {'other': 2, 'refund': 2, 'shipping': 1, 'technical': 1}
- average_confidence: 0.2366
- average_satisfaction: 4.5 (2 ratings)
```

## Architecture

| Module | Responsibility |
| --- | --- |
| `ingest.py` | Read `.txt`/`.md` documents, chunk them, keep source/title metadata |
| `retrieval.py` | TF-IDF + hashed-vector retrieval with fused ranking |
| `responder.py` | Draft replies with citations, AI disclosure, and escalation |
| `escalation.py` | Human-escalation rules with reasons |
| `tickets.py` | Ticket category and priority classification |
| `analytics.py` | JSONL session logging and support statistics |
| `llm.py` | `LLMProvider` protocol + offline `LocalTemplateLLM` |
| `cli.py` | `ingest` / `ask` / `stats` subcommands |

### Local mode vs. LLM integration

The default `LocalTemplateLLM` composes answers by selecting the most
relevant sentences from retrieved evidence and attaching citations. It runs
offline, is deterministic, and cannot invent facts.

To use a hosted model (OpenAI, Claude, or any other API), implement the
`LLMProvider` protocol in your own deployment code:

```python
from ai_support_agent_kit import Responder

class MyLLM:
    def generate(self, question, evidence):
        # Call your provider here. Read the API key from an environment
        # variable or secret manager; instruct the model to answer ONLY
        # from the evidence chunks and to keep their citations.
        ...

agent = Responder(chunks, llm=MyLLM())
```

This package ships no API keys and makes no network calls; key management and
provider billing stay in your deployment. The escalation, citation, and
disclosure layers keep working regardless of which provider drafts the text.

## Compliance notes

- **AI identity disclosure** — every reply begins by identifying the agent as
  an AI assistant that can connect the customer to a human. Do not remove
  this disclosure; many jurisdictions and platforms require it.
- **Sensitive intents go to humans** — refunds, complaints, legal threats,
  compensation demands, and strongly negative sentiment are escalated with
  reasons instead of being handled autonomously.
- **No medical or legal advice** — questions matching medical or legal topics
  are escalated immediately; the kit has no templates for diagnoses,
  medication, or legal opinions.
- **Grounded answers only** — with no supporting evidence the agent says it
  cannot confirm the answer rather than guessing. Always review escalation
  reasons and sample drafts before sending them to real customers.

## Limitations

- Retrieval is lexical (TF-IDF + hashed term vectors), not semantic embedding
  search; paraphrases with no shared vocabulary may miss.
- The local template drafter copies evidence sentences; it does not rewrite
  tone, translate, or reason across documents.
- Escalation and ticket rules are keyword-based and tuned for e-commerce
  support; review and extend the keyword lists for your domain and language.
- Chunking is paragraph/length based; tables and complex Markdown layouts
  are treated as plain text.

## Using this as a service deliverable

This kit is designed as the delivery base for a freelance "AI customer
support bot" service (for example a Fiverr gig for small shops):

1. Collect the client's FAQ, shipping, returns, and warranty documents.
2. Ingest them, tune the confidence threshold on sample questions, and review
   the escalation reasons with the client.
3. Deliver the local agent for instant, citation-backed answers, with
   automatic handoff to the client's human inbox for refunds and complaints.
4. Optionally wire a hosted LLM through `LLMProvider` for more natural
   phrasing, keeping the same grounding and escalation guardrails.
5. Use the JSONL analytics (auto-resolution rate, escalation rate, category
   mix) as the monthly report you show the client.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## Roadmap

- Optional embedding-based retrieval behind the same `Retriever` interface.
- Conversation memory across turns with per-session escalation state.
- Webhook adapters for common shop platforms and helpdesk inboxes.
- Per-client keyword packs and threshold calibration from labelled logs.

## License

MIT — see [LICENSE](LICENSE).


## FAQ
### How can a small e-commerce shop answer support questions with AI without hallucinating policies?

Point ai-support-agent-kit at your help documents. It retrieves the relevant passages and drafts replies where every factual sentence cites its source chunk. If retrieval confidence is too low, it says it cannot confirm the answer and escalates to a human — it never invents a shipping or returns policy.
### Does it send my customer data to an external AI API?

Not in the default local mode: retrieval and drafting run entirely on your machine with the Python standard library and make no network calls. You can review every draft before sending.
### Which conversations get escalated to a human automatically?

Low-confidence answers, refund intent, complaints and legal threats (English and Chinese keywords), negative sentiment, and medical/legal topics — each with a machine-readable escalation reason for your team.
### Can it triage and measure support work?

Yes. Tickets are categorized (billing, refund, shipping, technical, account, other) and prioritized (urgent to low) from keywords, amounts, and urgency signals, and JSONL session logs produce auto-resolution rate, escalation rate, category distribution, and 1-5 satisfaction analytics.
---

*Need this adapted to your files and rules, or done for you? Custom service: [AI Customer-Support Chatbot — grounded in your own docs](https://www.fiverr.com/dishaodev/build-an-ai-customer-support-chatbot-for-your-website-with-your-own-docs) (from $80). Related open-source tools: [review-reply-assistant](https://github.com/xx6708603-sys/review-reply-assistant), [customer-feedback-analyzer](https://github.com/xx6708603-sys/customer-feedback-analyzer), [email-automation-kit](https://github.com/xx6708603-sys/email-automation-kit).*
