# Release notes

## v2.0.0 - 2026-12-10

First PyPI-ready release of the zero-dependency, local-first AI
customer-support agent. The v1 API is unchanged; v2 adds the three
capabilities a shippable support bot needs most.

### Highlights

- **Multi-turn memory** (`MemoryStore`): per-session turns and
  confirmed slots (order id, amount, email, phone). Follow-ups like
  "What about express?" are expanded with the session topic before
  retrieval; the expanded `resolved_query` is exposed for auditing.
  Sessions are bounded by turn caps, an LRU cap, and TTL expiry.
- **Intent confidence + human handoff queue** (`classify_intent`,
  `HandoffQueue`): every question gets an intent and a calibrated
  confidence. Sensitive intents (complaint, refund dispute, legal,
  medical) and low-confidence conversations enter a priority queue
  with per-priority SLA budgets, wait-time aging, and `claim()`
  semantics so two agents never answer the same ticket.
- **Incremental knowledge-base index** (`IncrementalIndex`): add,
  update, or delete a document by touching only its postings - no
  full rebuild, JSON persistence included. Randomized differential
  tests prove incremental results identical to a from-scratch
  rebuild and to a brute-force reference.

### Measured performance (local, seeded synthetic corpora)

- Index 5,000 documents: ~1.1-1.9 s; 1,000 queries at ~7.6-12 ms.
- Incremental update of 100 documents: ~0.02 s vs. ~1.1-1.2 s for a
  full rebuild (58-71x faster).
- Same-corpus comparison (1,200 FAQs, 240 labelled turns): index
  build 0.16-0.17 s, mean answer latency 3.5-4.1 ms, handoff
  precision/recall 1.00/1.00 on the synthetic labelled set. See
  `benchmarks/compare.py` and the README comparison section for the
  full table and caveats.

### Packaging and docs

- `pip install ai-support-agent-kit` (name verified available on
  PyPI on 2026-12-10; zero runtime dependencies, Python >= 3.11,
  console script `ai-support-agent-kit`).
- Documentation site in `docs/` (quick start, API reference, six
  runnable scenario examples with verified output, comparison,
  FAQ), deployable to GitHub Pages via `ci/pages.yml`.
- Six scenario examples in `examples/` (e-commerce, SaaS,
  appointments, warranty, handoff queue, live index updates) plus
  the end-to-end `examples/demo.py`.
- Issue templates and `CONTRIBUTING.md` with the project's hard
  constraints and release checklist.

### Compatibility

`Responder(chunks).answer(question)`, ingestion, retrieval,
escalation, tickets, analytics, and the `LLMProvider` seam behave
exactly as in v1; all 48 v1 tests pass unmodified. The suite now
totals 195 tests.

### Known limitations

Lexical (not semantic) retrieval; heuristic follow-up resolution;
keyword-based intent/escalation tuned for e-commerce wording;
in-process queue/memory (persist via `export()` / `to_dict()`).
See the README Limitations section.

### Upgrade

```bash
pip install --upgrade ai-support-agent-kit
```

No code changes are required. To adopt v2 features, construct the
responder with `Responder.from_index(index, memory=MemoryStore(),
handoff_queue=HandoffQueue())` and call `chat(session_id, question)`.
