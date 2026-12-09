# Contributing to ai-support-agent-kit

Thanks for helping improve a zero-dependency, local-first support agent.
This project is deliberately narrow: document-grounded answers with
citations, multi-turn memory, intent confidence with a human handoff
queue, and an incremental knowledge-base index - all in the Python
standard library.

## Hard constraints (please design within these)

1. **Zero runtime dependencies.** `pyproject.toml` keeps
   `dependencies = []`. New code uses only the standard library.
2. **No network calls in the default local mode.** Hosted-model access
   stays behind the `LLMProvider` protocol in downstream code.
3. **Grounded answers only.** No invented policies: every factual
   sentence cites a source chunk, the AI disclosure stays, and
   sensitive conversations escalate to humans with reasons.
4. **Python >= 3.11**, tested on 3.11 and 3.12.

## Development setup

```bash
git clone https://github.com/shaodi2026/ai-support-agent-kit.git
cd ai-support-agent-kit
PYTHONPATH=. python3 -m unittest discover -s tests -v   # 195 tests
python3 examples/demo.py                                # end-to-end demo
python3 benchmarks/bench.py                             # performance
python3 benchmarks/compare.py                           # comparison subset
```

No installation step is needed for development; the package runs from
the repository root.

## Making changes

- **Tests first for behaviour changes.** Retrieval, index, memory,
  intent, handoff, and escalation behaviour are covered by unit and
  randomized differential tests (incremental index vs. rebuild vs.
  brute force; handoff ordering vs. naive sort; memory expiry vs. a
  naive reference). Keep those properties green and add cases for new
  behaviour in the matching `tests/test_*.py` file.
- **Keep examples verbatim.** README and `docs/` example outputs must
  match real runs. If you change output text, re-run the demo/scenario
  and paste the new output exactly.
- **Determinism.** Anything time-based takes an injectable `clock`;
  benchmarks use fixed seeds. Avoid wall-clock or randomness in tests
  without a seed.
- **Keyword changes** (intent/escalation/tickets) should include a
  before/after note: which questions change classification, verified
  against `benchmarks/compare.py` where practical.
- **Docs.** Public API changes update `docs/api.html`, the README
  architecture table, and `CHANGELOG.md` (Unreleased section).

## Pull requests

- One logical change per PR; describe the support scenario it improves.
- CI must pass on Python 3.11 and 3.12 (`.github/workflows/tests.yml`).
- Note any benchmark movement (`benchmarks/bench.py`) for
  performance-sensitive changes.

## Versioning and releases

The project uses [Semantic Versioning](https://semver.org/):

- **MAJOR** - incompatible API changes (e.g. `Answer` field removal).
- **MINOR** - backwards-compatible features (new optional parameters,
  new modules, new CLI subcommands).
- **PATCH** - backwards-compatible fixes (keyword tuning that only
  corrects misclassification, documentation, packaging).

Release checklist:

1. Update `__version__` in `ai_support_agent_kit/__init__.py` and
   `version` in `pyproject.toml` (they must match).
2. Move the `CHANGELOG.md` Unreleased entries into a dated section and
   refresh `RELEASE-NOTES.md`.
3. Run the full test suite and the demo; verify README example output.
4. Build and smoke-test the distributions locally:
   `python3 -m build`, then install the wheel into a clean venv and
   run a multi-turn question plus a handoff decision.
5. Tag `vX.Y.Z` and publish to PyPI (maintainer step).

## Reporting issues

Use the issue templates: bug reports need a minimal reproduction with
`answer.to_dict()` output (customer data removed); feature requests
should address the three hard constraints above.
