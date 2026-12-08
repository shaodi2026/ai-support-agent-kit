"""Command-line interface: ingest / ask / stats."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analytics import SessionLogger, stats_from_file
from .ingest import ingest_directory
from .responder import Responder


def _cmd_ingest(args: argparse.Namespace) -> int:
    chunks = ingest_directory(args.path, max_chars=args.max_chars)
    print(f"Ingested {len(chunks)} chunks from {args.path}")
    for chunk in chunks:
        print(f"- {chunk.citation} {chunk.title} ({len(chunk.text)} chars)")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as handle:
            for chunk in chunks:
                handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        print(f"Wrote chunks to {args.out}")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    chunks = ingest_directory(args.kb)
    responder = Responder(chunks)
    answer = responder.answer(args.question)
    print(answer.text)
    print(f"[confidence={answer.confidence:.3f} escalate={answer.escalate} "
          f"category={answer.category} priority={answer.priority}]")
    if answer.escalation_reasons:
        print(f"[reasons: {', '.join(answer.escalation_reasons)}]")
    if args.log:
        SessionLogger(args.log).log_answer(answer)
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    print(json.dumps(stats_from_file(args.log), indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ai-support-agent-kit",
                                     description="Local AI customer-support agent kit")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Ingest a .txt/.md knowledge base directory")
    ingest.add_argument("path")
    ingest.add_argument("--max-chars", type=int, default=600)
    ingest.add_argument("--out", help="Optional JSONL file to write chunks to")
    ingest.set_defaults(func=_cmd_ingest)

    ask = sub.add_parser("ask", help="Ask a question against a knowledge base")
    ask.add_argument("question")
    ask.add_argument("--kb", required=True, help="Knowledge base directory")
    ask.add_argument("--log", help="Optional JSONL session log to append to")
    ask.set_defaults(func=_cmd_ask)

    stats = sub.add_parser("stats", help="Print analytics for a JSONL session log")
    stats.add_argument("--log", required=True)
    stats.set_defaults(func=_cmd_stats)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
