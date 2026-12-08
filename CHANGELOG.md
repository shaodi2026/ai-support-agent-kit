# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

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
