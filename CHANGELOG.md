# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.0.0] - 2026-12-10

### Added

- PyPI packaging: `pyproject.toml` declares zero runtime dependencies
  (`dependencies = []`), Python >= 3.11, project URLs (homepage,
  documentation, repository, issues, changelog), full classifiers, and
  the `ai-support-agent-kit` console script; `MANIFEST.in` ships docs,
  examples, and benchmarks in the sdist. The distribution name
  `ai-support-agent-kit` was verified available on PyPI (JSON API 404)
  on 2026-12-10. Local sdist/wheel builds and a clean-venv wheel
  install were smoke-tested (index build, multi-turn Q&A, handoff
  decision) before release.
- Documentation site in `docs/` (static HTML, no build step): quick
  start, API reference, six runnable scenario examples with verbatim
  verified output, a measured comparison page, and an FAQ. GitHub
  Pages deployment via `ci/pages.yml` (mirrored to
  `.github/workflows/pages.yml`) or the branch `/docs` folder.
- Six scenario examples in `examples/`: e-commerce after-sales, SaaS
  support, appointment consulting, warranty/repair triage, the
  handoff queue with SLA states, and live incremental index updates.
- Same-corpus comparison benchmark (`benchmarks/compare.py`): 1,200
  FAQs and 240 labelled turns run against ChatterBot 1.2.19's
  BestMatch subset, with Rasa and Botpress compared from public
  documentation; results and methodology in the README comparison
  section.
- Release process files: `RELEASE-NOTES.md`, `CONTRIBUTING.md`
  (hard constraints, test/verbatim-output rules, SemVer policy and
  release checklist), and GitHub issue templates for bug reports and
  feature requests.

- Multi-turn conversation memory (`memory.py`): per-session turns and
  confirmed slots (order id, amount, email, phone), follow-up resolution
  that expands questions like "What about express?" / "那退款呢" with the
  session topic, TTL expiry, LRU capacity bounds, and dict serialization.
- Intent classification with confidence (`intent.py`): weighted keyword
  scoring across 11 intents, margin-based confidence in `[0, 1)`,
  sensitive-intent flags (complaint, refund dispute, legal, medical), and
  `decide_handoff` threshold logic.
- Human handoff queue (`handoff.py`): priority ordering with sensitive and
  low-confidence bonuses plus wait-time aging, per-priority SLA budgets
  with `ok` / `at_risk` / `breached` states, claim/resolve/requeue with
  double-claim protection, dedupe, JSON export, and queue statistics.
- Incremental knowledge-base index (`index.py`): inverted index where
  add/update/remove touch only the changed document's postings, JSON
  persistence, and search results identical to a full rebuild (proven by
  randomized differential tests against rebuild and brute-force scoring).
- `Responder` v2 wiring: `answer(question, session_id=...)` and `chat()`,
  optional `memory` / `handoff_queue` / `intent_threshold` / `index`
  parameters, `Responder.from_index`, live `add_document` /
  `update_document` / `remove_document`, and new `Answer` fields (`intent`,
  `intent_confidence`, `session_id`, `resolved_query`, `handoff_ticket_id`).
- CLI: new `chat` (multi-turn from stdin) and `index` (build/persist)
  subcommands; `ask` accepts `--index` and `--session`.
- Benchmarks in `benchmarks/bench.py` (5,000-document indexing, 1,000
  queries, 100-document incremental update vs. full rebuild, queue
  throughput) with locally measured numbers in the README.
- Test suite grown from 48 to 195 tests, including randomized differential
  tests for the incremental index, handoff ordering, and memory expiry.

### Changed

- Evidence relevance filter in reply drafting tightened (evidence must
  score at least 60% of the best match, was 45%) so drafts cite fewer
  off-topic chunks.
- Demo rewritten to show a multi-turn conversation, the handoff queue
  with SLA states and claiming, and a live incremental index update.

### Compatibility

- The v1 API is unchanged: `Responder(chunks).answer(question)`, ingestion,
  retrieval, escalation, tickets, analytics, and the `LLMProvider` seam all
  behave as before; all 48 v1 tests pass unmodified.

## [0.1.0] - 2026-12-08

### Added

- Document ingestion for `.txt` / `.md` directories with paragraph- and
  length-based chunking and source/title metadata.
- Local dual-path retrieval: hand-written TF-IDF cosine plus hashed-vector
  cosine, fused ranking with per-result scores.
- Evidence-grounded reply drafts with `[Source: file#chunk]` citations and
  an AI-assistant disclosure in every reply.
- "Cannot confirm, escalate to a human" behaviour when no evidence clears the
  confidence threshold, instead of inventing an answer.
- Human-escalation rules for low confidence, sensitive keywords (English and
  Chinese), refund intent, negative sentiment, and medical/legal topics.
- Rule-based ticket classification (billing, refund, shipping, technical,
  account, other) and priority scoring (urgent, high, normal, low) using
  keyword, amount, and urgency signals.
- JSONL session logging plus analytics: auto-resolution rate, escalation
  rate, category/priority distribution, average confidence, and satisfaction
  ratings.
- `LLMProvider` protocol with an offline `LocalTemplateLLM` implementation,
  ready for hosted-model adapters in downstream code.
- CLI with `ingest`, `ask`, and `stats` subcommands.
- Runnable end-to-end demo in `examples/demo.py`.
