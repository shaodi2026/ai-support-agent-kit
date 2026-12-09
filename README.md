# ai-support-agent-kit

[![Tests](https://github.com/shaodi2026/ai-support-agent-kit/actions/workflows/tests.yml/badge.svg)](https://github.com/shaodi2026/ai-support-agent-kit/actions/workflows/tests.yml) ![License: MIT](https://img.shields.io/badge/license-MIT-green) ![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue) ![PyPI: pending release](https://img.shields.io/badge/PyPI-pending%20release-lightgrey) <!-- PyPI badge placeholder: swap in the live version badge after the first PyPI publish -->

**Install** (effective once the PyPI release is published; the name `ai-support-agent-kit` was verified available on PyPI on 2026-12-10):

```bash
pip install ai-support-agent-kit
```

**Documentation:** [shaodi2026.github.io/ai-support-agent-kit](https://shaodi2026.github.io/ai-support-agent-kit/) — quick start, [API reference](https://shaodi2026.github.io/ai-support-agent-kit/api.html), [runnable examples](https://shaodi2026.github.io/ai-support-agent-kit/examples/index.html), [comparison benchmark](https://shaodi2026.github.io/ai-support-agent-kit/comparison.html), [FAQ](https://shaodi2026.github.io/ai-support-agent-kit/faq.html). Until the PyPI release lands, clone this repository and run `python3 examples/demo.py` — no installation is required.

**A zero-dependency, local-first AI customer-support agent that answers from your own help documents with citations, remembers multi-turn context, and hands risky conversations to humans through an SLA-tracked queue — no network calls, no invented policies.**

Point it at a folder of help documents (`.txt` / `.md`) and it drafts
evidence-grounded replies, escalates risky conversations to a human, triages
tickets, and reports support analytics — with **zero dependencies** and **no
network calls** in the default local mode.

Built for Python 3.11+ using only the standard library. v2 adds multi-turn
session memory, intent confidence with a human handoff queue, and an
incremental knowledge-base index (see [What's new in v2](#whats-new-in-v2)).

## Who this is for

- Small e-commerce stores and independent shop owners who answer the same
  shipping, returns, warranty, and account questions every day.
- Freelancers and agencies delivering an "AI support bot" for a client who
  need a dependable, auditable base instead of a black-box chatbot.
- Teams that want replies grounded in their own documents, with citations,
  rather than a model inventing policies.

## Quick start

Three steps, no installation required:

```bash
git clone https://github.com/shaodi2026/ai-support-agent-kit.git
cd ai-support-agent-kit
python3 examples/demo.py
```

Or use the library directly (multi-turn + handoff queue + incremental index):

```python
from ai_support_agent_kit import (
    HandoffQueue, IncrementalIndex, MemoryStore, Responder,
)

index = IncrementalIndex()
index.add_document("shipping.md", open("docs/shipping.md").read(), source="shipping.md")
queue = HandoffQueue()
agent = Responder.from_index(index, memory=MemoryStore(), handoff_queue=queue)

answer = agent.chat("customer-42", "How long does standard shipping take?")
print(answer.text)                 # AI disclosure + cited sentences
followup = agent.chat("customer-42", "What about express?")
print(followup.resolved_query)     # topic terms carried into the follow-up
print(queue.stats())               # escalated conversations waiting for a human
```

The v1 API still works unchanged:

```python
from ai_support_agent_kit import Responder, ingest_directory

chunks = ingest_directory("docs/")          # your .txt / .md help files
agent = Responder(chunks)
answer = agent.answer("How long does standard shipping take?")
print(answer.text, answer.escalate, answer.category, answer.priority)
```

CLI:

```bash
python3 -m ai_support_agent_kit ingest docs/
python3 -m ai_support_agent_kit index --kb docs/ --out index.json
python3 -m ai_support_agent_kit ask "How long does shipping take?" --index index.json
printf 'How long does shipping take?\nWhat about express?\n' | \
  python3 -m ai_support_agent_kit chat --kb docs/ --session demo
python3 -m ai_support_agent_kit stats --log sessions.jsonl
```

## What's new in v2

| Feature | What it does |
| --- | --- |
| **Multi-turn memory** (`MemoryStore`) | Per-`session_id` memory of the last N turns plus confirmed slots (order id, amount, email, phone). Follow-ups like "What about express?" or "那退款呢" are expanded with the session topic before retrieval. Bounded by a per-session turn cap, an LRU session cap, and TTL expiry — all configurable, clock injectable. |
| **Intent confidence + handoff queue** (`classify_intent`, `HandoffQueue`) | Every question gets an intent and a confidence in `[0, 1)`. Below the threshold (default 0.45) or on a sensitive intent (complaint, refund dispute, legal, medical) the conversation enters a priority queue with per-priority SLA budgets, wait-time aging, `claim()` so two agents never take the same ticket, and JSON export. |
| **Incremental index** (`IncrementalIndex`) | Add / update / delete documents by touching only their postings — no full rebuild. Persists to JSON and reloads identically. Randomized differential tests prove incremental results equal a from-scratch rebuild and a brute-force reference. |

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
- **Multi-turn context** — follow-up questions inherit the session topic and
  confirmed slots; sessions expire after a configurable idle TTL.
- **Intent confidence** — weighted keyword scoring per intent; the margin
  over the runner-up becomes a calibrated confidence score.
- **Human handoff queue** — priority ordering (priority level + sensitive
  bonus + low-confidence bonus + wait-time aging), SLA states
  (`ok` / `at_risk` / `breached`), claim/resolve/requeue, dedupe, export.
- **Human escalation rules** — low confidence, sensitive keywords (English
  and Chinese: complaints, legal threats, compensation, fraud), refund
  intent, negative sentiment, and medical/legal topics all escalate with
  machine-readable reasons.
- **Ticket triage** — rule-based categories (`billing`, `refund`, `shipping`,
  `technical`, `account`, `other`) and priorities (`urgent`, `high`,
  `normal`, `low`) driven by keywords, monetary amounts, and urgency signals.
- **Incremental indexing** — inverted index with per-document updates and
  JSON persistence; updates take effect live in a running `Responder`.
- **Analytics** — JSONL session logs with auto-resolution rate, escalation
  rate, category/priority distribution, average confidence, and 1–5
  satisfaction ratings.

## Example output

Real output of `python3 examples/demo.py` (verified verbatim against the
current code):

```text
Knowledge base: 3 documents, 3 chunks (incremental index, 72 terms)

Multi-turn conversation (session demo-1):

Q: How long does standard shipping take?
A: Hello, I am an AI assistant. I can help with common questions, and I will connect you with a human agent when needed. Standard shipping takes 3 to 5 business days after your order ships. [Source: shipping.md#0] Express shipping takes 1 to 2 business days and costs $12. [Source: shipping.md#0]
   confidence=0.261 intent=shipping intent_confidence=0.667 escalate=False category=shipping priority=normal

Q: What about express?
   resolved_query: long standard shipping take What about express?
A: Hello, I am an AI assistant. I can help with common questions, and I will connect you with a human agent when needed. Standard shipping takes 3 to 5 business days after your order ships. [Source: shipping.md#0] Express shipping takes 1 to 2 business days and costs $12. [Source: shipping.md#0]
   confidence=0.268 intent=shipping intent_confidence=0.667 escalate=False category=shipping priority=normal

Q: Can I return an unused item for an exchange?
A: Hello, I am an AI assistant. I can help with common questions, and I will connect you with a human agent when needed. You can return an unused item within 30 days of delivery for an exchange or store credit. [Source: returns.md#1] Start a return from your account page and print the prepaid return label. [Source: returns.md#1]
   confidence=0.416 intent=returns intent_confidence=0.800 escalate=False category=refund priority=normal

Q: What about a refund for order ORD-12345?
   resolved_query: return unused item exchange What about a refund for order ORD-12345?
A: Hello, I am an AI assistant. I can help with common questions, and I will connect you with a human agent when needed. You can return an unused item within 30 days of delivery for an exchange or store credit. [Source: returns.md#1] Start a return from your account page and print the prepaid return label. [Source: returns.md#1] I am escalating this conversation to a human agent who will follow up with you.
   confidence=0.248 intent=returns intent_confidence=0.533 escalate=True category=refund priority=high
   reasons: refund_intent:refund
   handoff_ticket: 1

Q: This is terrible, I want a refund of $80 right now!
A: Hello, I am an AI assistant. I can help with common questions, and I will connect you with a human agent when needed. I cannot confirm the answer to that from our help documents, so I am escalating this to a human agent who can help you directly.
   confidence=0.000 intent=refund intent_confidence=0.714 escalate=True category=refund priority=urgent
   reasons: refund_intent:refund, negative_sentiment:terrible, low_confidence:0.000, no_evidence
   handoff_ticket: 2

Q: I have chest pain, what medication dosage should I take?
A: Hello, I am an AI assistant. I can help with common questions, and I will connect you with a human agent when needed. I am escalating this conversation to a human agent who will follow up with you.
   confidence=0.000 intent=medical intent_confidence=0.895 escalate=True category=other priority=normal
   reasons: medical_topic:chest pain, medical_topic:medication, medical_topic:dosage, sensitive_intent:medical
   handoff_ticket: 3

Q: Do you sell gift wrapping for birthday parties?
A: Hello, I am an AI assistant. I can help with common questions, and I will connect you with a human agent when needed. I cannot confirm the answer to that from our help documents, so I am escalating this to a human agent who can help you directly.
   confidence=0.000 intent=general intent_confidence=0.000 escalate=True category=other priority=normal
   reasons: low_confidence:0.000, low_intent_confidence:0.000, no_evidence
   handoff_ticket: 4

Session slots: {'order_id': 'ORD-12345', 'amount': 80.0}

Handoff queue after 400s (service order):
- ticket 2 priority=urgent intent=refund wait=400s sla=breached effective_priority=106.2
- ticket 3 priority=high intent=medical wait=400s sla=ok effective_priority=94.4
- ticket 1 priority=high intent=returns wait=400s sla=ok effective_priority=78.0
- ticket 4 priority=normal intent=general wait=400s sla=ok effective_priority=53.3
agent-1 claimed ticket 2 ('This is terrible, I want a refund of $80 right now!')
Queue stats: waiting=3 claimed=1 breached=0 at_risk=0

Incremental index update (shipping policy changes):
update touched 1 chunk(s); corpus still 3 chunks
Q: How long does standard shipping take?
A: Hello, I am an AI assistant. I can help with common questions, and I will connect you with a human agent when needed. Standard shipping takes 4 to 6 business days after your order ships. [Source: shipping.md#3] Express shipping takes 1 to 2 business days and costs $12. [Source: shipping.md#3]

Ticket classification examples:
- 'Urgent: my package tracking shows lost, order is $650' -> category=shipping priority=urgent
- 'How do I change my account password?' -> category=account priority=low
- 'My invoice shows a double charge' -> category=billing priority=normal

Session stats:
- total_interactions: 8
- auto_resolution_rate: 0.5
- escalation_rate: 0.5
- category_distribution: {'other': 2, 'refund': 3, 'shipping': 3}
- average_confidence: 0.1818
- average_satisfaction: 4.5 (2 ratings)
```

## Performance

Measured locally with `python3 benchmarks/bench.py` （本机实测， seeded
synthetic corpus; this machine is shared, so treat the numbers as
order-of-magnitude):

| Benchmark | Result （本机实测） |
| --- | --- |
| Index 5,000 documents | ~1.1–1.9 s (0.2–0.4 ms/doc) |
| 1,000 queries, top_k=3 | ~7.6–12 ms/query |
| Incremental update of 100 documents | ~0.02 s (0.17–0.19 ms/doc) |
| Full rebuild of 5,000 documents | ~1.1–1.2 s — the incremental 100-doc update is ~58–71x faster |
| Handoff queue: enqueue + claim 1,000 tickets | ~1.0–1.7 ms/ticket |

The synthetic corpus uses a small shared vocabulary, so almost every
document is a query candidate — a worst case for query latency. Real help
centers with more varied wording produce smaller candidate sets and faster
queries.

## Architecture

| Module | Responsibility |
| --- | --- |
| `ingest.py` | Read `.txt`/`.md` documents, chunk them, keep source/title metadata |
| `retrieval.py` | TF-IDF + hashed-vector retrieval with fused ranking (v1 fixed-corpus retriever) |
| `index.py` | Incremental inverted index: add/update/remove, JSON persistence, rebuild-identical search |
| `memory.py` | Per-session turns, slots, follow-up resolution, TTL/LRU bounds |
| `intent.py` | Intent classification with confidence, sensitive-intent flags, handoff decision |
| `handoff.py` | Priority handoff queue with SLA tracking, claim/resolve/requeue, export |
| `responder.py` | Draft replies with citations, AI disclosure, escalation, memory/queue wiring |
| `escalation.py` | Human-escalation rules with reasons |
| `tickets.py` | Ticket category and priority classification |
| `analytics.py` | JSONL session logging and support statistics |
| `llm.py` | `LLMProvider` protocol + offline `LocalTemplateLLM` |
| `cli.py` | `ingest` / `ask` / `chat` / `index` / `stats` subcommands |

### How the v2 pieces fit together

`Responder.answer(question, session_id=...)` runs: memory resolves the
follow-up into a self-contained query → intent classification scores it →
escalation rules and the intent threshold decide handoff → the incremental
index (or v1 retriever) finds evidence → the local template drafter (or
your `LLMProvider`) composes a cited reply → the turn is stored in memory
and, if escalated, a ticket lands in the handoff queue. Every layer is
optional: `Responder(chunks)` behaves exactly as in v1.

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

## Comparison with similar tools （与同类工具对比）

Same-corpus benchmark, measured locally on 2026-12-10 with
`python3 benchmarks/compare.py --chatterbot` (shared machine — treat
timings as order-of-magnitude). Inputs are identical for every system
that runs: a 1,200-document FAQ knowledge base (6 topics × 200, seed
20261210) and 240 labelled turns (100 direct, 80 multi-turn, 60 that
should be handed to a human). The grounded-answer proxy requires the
reply to mention the topic's defining keyword (and, for this kit, to
carry a citation); the synthetic vocabulary is aligned with support
wording, so accuracy figures are an upper-bound sanity check, not a
field trial. ChatterBot 1.2.19 (BestMatch) was trained on Q/A pairs
authored from the same FAQ facts in the same phrasing family — its
native FAQ mode; it exposes no intent or handoff API, so those cells
read "not provided", not zero. Rasa and Botpress are compared from
public documentation: Rasa 3.6.21 requires Python <3.11 per its PyPI
metadata and cannot be installed on this Python 3.12 machine, and
Botpress is a TypeScript platform rather than a Python package.

| Metric （实测， this machine) | ai-support-agent-kit 2.0.0 | ChatterBot 1.2.19 BestMatch |
| --- | --- | --- |
| Index / train 1,200 FAQs | 0.16–0.17 s | 10.1–11.3 s |
| Update 100 documents | 0.014 s (incremental, no rebuild) | retrain (no incremental update API) |
| Per-question latency, mean / median (240 turns) | 3.5–4.1 ms / 2.6–3.0 ms | 24.7–28.7 ms / 16.5–17.0 ms |
| Grounded-answer proxy (180 answerable turns) | 180/180, with `[Source: ...]` citations | 145–147/180 (80.6–81.7%), no citations |
| Intent accuracy (140 labelled turns) | 140/140 (synthetic upper bound) | not provided (no intent API) |
| Handoff precision / recall (60 should-escalate) | 1.00 / 1.00 (TP 60, FP 0, FN 0) | not provided (no handoff API) |
| Install footprint | 0 dependencies; 272 KB package source | 50 packages installed; 361 MB site-packages incl. spaCy model |
| Runtime network calls | none (local mode) | none after install (local storage adapters) |

| Capability （文档对照） | ai-support-agent-kit | ChatterBot | Rasa | Botpress |
| --- | --- | --- | --- | --- |
| Form factor | Python library + CLI, stdlib only | Python dialog-engine library | Python ML framework (NLU + dialogue policies, YAML training data) | TypeScript platform (Studio visual builder, Desk, Webchat) |
| Knowledge source | Your `.txt`/`.md` documents, incremental index | Trained conversation pairs / corpora | Training examples, stories, rules; retrieval via custom actions | Knowledge Bases over documents/websites (RAG) |
| Citations on answers | Yes, per sentence | No | Via custom actions (not built in) | Knowledge agent answers (platform feature) |
| Human handoff | Built-in SLA queue with claim semantics | Not provided | Fallback/handoff patterns via rules and channels | Desk / HITL escalation (platform feature) |
| Multi-turn memory | Built-in session memory + slots | Conversation storage (no slot/topic resolution) | Tracker + slots (core feature) | Conversation memory agents (platform feature) |
| Dependencies | 0 | spaCy, SQLAlchemy, etc. (5 direct) | 95 requirement entries on PyPI (3.6.21) | Node/TypeScript stack or hosted cloud |
| Best fit | Small shops and freelancers needing auditable, doc-grounded support offline | General-purpose chatbots trained on dialog data | Teams building custom ML assistants with training pipelines | Teams wanting a visual, multi-channel agent platform |

Sources: PyPI metadata for [ChatterBot](https://pypi.org/pypi/ChatterBot/json)
and [Rasa](https://pypi.org/pypi/rasa/json) (versions, Python bounds,
requirement counts; checked 2026-12-10) and the Botpress
behavior/handoff documentation at
[botpress.com/docs](https://botpress.com/docs/viber/build/behavior/).
Rasa and Botpress are broader platforms; this kit deliberately covers
the narrower document-grounded support subset with no dependencies.
Full methodology: [comparison page](https://shaodi2026.github.io/ai-support-agent-kit/comparison.html).

## How this differs from similar tools

- **vs. hosted chatbot builders (Intercom Fin, Zendesk AI, etc.)** — those
  send your documents and customer conversations to a vendor cloud and bill
  per resolution. This kit runs entirely on your machine, costs nothing per
  answer, and every draft is auditable down to the cited chunk. You give up
  their polish and integrations; you keep your data and your margins.
- **vs. RAG frameworks (LangChain, LlamaIndex)** — those are general-purpose
  building blocks that assume an LLM API and a vector database. This kit is
  a finished support workflow (ingest → retrieve → draft → escalate →
  triage → analytics) with the guardrails already wired, and it works with
  no API key at all. If you later want embeddings or a hosted model, the
  `Retriever`/`LLMProvider` seams are where they plug in.
- **vs. helpdesk auto-reply macros** — macros are static text a human still
  has to pick. Here the reply is assembled from your current documents at
  answer time, so updating a policy document updates future answers —
  incrementally, without re-indexing everything.
- **vs. "AI agent" starter templates** — most demos stop at a chat loop.
  The unglamorous parts that decide whether a support bot is safe to ship —
  no-evidence honesty, sensitive-intent handoff with SLA tracking, claim
  semantics so two agents don't double-answer, session expiry — are the
  core of this kit, and each is covered by tests.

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
- Follow-up resolution is heuristic (markers + short-question detection +
  topic terms), not full coreference resolution; ambiguous pronouns in long
  questions may not be expanded.
- Intent scoring is keyword-based; the confidence formula is calibrated for
  e-commerce support wording and should be re-tuned on your own logs.
- The local template drafter copies evidence sentences; it does not rewrite
  tone, translate, or reason across documents.
- Escalation and ticket rules are keyword-based and tuned for e-commerce
  support; review and extend the keyword lists for your domain and language.
- Chunking is paragraph/length based; tables and complex Markdown layouts
  are treated as plain text.
- The handoff queue and memory store are in-process; persist them via
  `export()` / `to_dict()` if you need cross-restart durability.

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

195 automated tests (v1's 48 plus v2 coverage for memory, intent, handoff,
incremental indexing, and end-to-end integration), including randomized
differential tests: incremental index vs. full rebuild vs. brute-force
scoring, handoff ordering vs. a naive sort, and memory expiry vs. a naive
reference.

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
```

## Roadmap

- Optional embedding-based retrieval behind the same `Retriever` interface.
- Webhook adapters for common shop platforms and helpdesk inboxes.
- Per-client keyword packs and threshold calibration from labelled logs.
- Persistent handoff-queue backends (SQLite) behind the same queue API.

## License

MIT — see [LICENSE](LICENSE).

## FAQ

### How can a small e-commerce shop answer support questions with AI without hallucinating policies?

Point ai-support-agent-kit at your help documents. It retrieves the relevant passages and drafts replies where every factual sentence cites its source chunk. If retrieval confidence is too low, it says it cannot confirm the answer and escalates to a human — it never invents a shipping or returns policy.

### Does it send my customer data to an external AI API?

Not in the default local mode: retrieval and drafting run entirely on your machine with the Python standard library and make no network calls. You can review every draft before sending.

### Can it handle follow-up questions like "what about express?" or "那退款呢"?

Yes. With a `MemoryStore` attached, each session keeps its recent turns and confirmed slots (order id, amount, email). Follow-up questions are expanded with the session's topic terms before retrieval, so "What about express?" after a shipping question searches for express shipping — and the expanded `resolved_query` is exposed on every answer for auditing.

### Which conversations get escalated to a human automatically, and how are they queued?

Low retrieval confidence, low intent confidence (below 0.45 by default), sensitive intents (complaints, refund disputes, legal, medical), refund intent, complaints and legal threats (English and Chinese keywords), negative sentiment, and medical/legal topics — each with a machine-readable reason. Escalated conversations enter the handoff queue ordered by priority, sensitive/low-confidence bonuses, and wait-time aging; each priority level has an SLA budget with `ok` / `at_risk` / `breached` states, and agents claim tickets so nobody double-answers.

### What happens when I update a help document — do I need to re-index everything?

No. `IncrementalIndex.update_document` touches only that document's postings (the demo shows a policy change taking effect after touching 1 chunk), and randomized differential tests prove the results match a full rebuild. The index also persists to JSON, so a restarted process loads it instead of re-ingesting.

### Can it triage and measure support work?

Yes. Tickets are categorized (billing, refund, shipping, technical, account, other) and prioritized (urgent to low) from keywords, amounts, and urgency signals, and JSONL session logs produce auto-resolution rate, escalation rate, category distribution, and 1-5 satisfaction analytics.

### How fast is it on a realistic knowledge base?

On this machine （本机实测）: indexing 5,000 documents takes about 1–2 seconds, queries run at roughly 8–12 ms even on a worst-case synthetic corpus where nearly every document shares vocabulary, and updating 100 documents incrementally takes about 0.02 s versus ~1.1 s for a full rebuild. Run `python3 benchmarks/bench.py` to measure on your hardware.

---

*Need this adapted to your files and rules, or done for you? Custom service: [AI Customer-Support Chatbot — grounded in your own docs](https://www.fiverr.com/dishaodev/build-an-ai-customer-support-chatbot-for-your-website-with-your-own-docs) (from $80). Related open-source tools: [review-reply-assistant](https://github.com/shaodi2026/review-reply-assistant), [customer-feedback-analyzer](https://github.com/shaodi2026/customer-feedback-analyzer), [email-automation-kit](https://github.com/shaodi2026/email-automation-kit).*
