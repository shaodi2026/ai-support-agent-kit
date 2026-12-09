"""Command-line interface: ingest / ask / chat / index / stats."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analytics import SessionLogger, stats_from_file
from .handoff import HandoffQueue
from .index import IncrementalIndex
from .ingest import SUPPORTED_SUFFIXES, ingest_directory
from .memory import MemoryStore
from .responder import Responder


def _build_index_from_kb(kb_path: str, max_chars: int = 600) -> IncrementalIndex:
    root = Path(kb_path)
    if not root.exists():
        raise FileNotFoundError(f"knowledge base directory not found: {root}")
    index = IncrementalIndex(max_chars=max_chars)
    files = [root] if root.is_file() else sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    for file_path in files:
        doc_id = file_path.name if root.is_file() else str(file_path.relative_to(root))
        index.add_document(
            doc_id,
            file_path.read_text(encoding="utf-8", errors="replace"),
            source=file_path.name,
        )
    return index


def _make_responder(args: argparse.Namespace, with_memory: bool = False) -> Responder:
    queue = HandoffQueue()
    memory = MemoryStore() if with_memory else None
    if getattr(args, "index", None):
        index = IncrementalIndex.load(args.index)
        return Responder(index=index, memory=memory, handoff_queue=queue)
    chunks = ingest_directory(args.kb)
    return Responder(chunks, memory=memory, handoff_queue=queue)


def _print_answer(answer) -> None:
    print(answer.text)
    print(f"[confidence={answer.confidence:.3f} escalate={answer.escalate} "
          f"category={answer.category} priority={answer.priority} "
          f"intent={answer.intent} intent_confidence={answer.intent_confidence:.3f}]")
    if answer.resolved_query and answer.resolved_query != answer.question:
        print(f"[resolved_query: {answer.resolved_query}]")
    if answer.escalation_reasons:
        print(f"[reasons: {', '.join(answer.escalation_reasons)}]")
    if answer.handoff_ticket_id is not None:
        print(f"[handoff_ticket: {answer.handoff_ticket_id}]")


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
    responder = _make_responder(args)
    answer = responder.answer(args.question, session_id=args.session)
    _print_answer(answer)
    if args.log:
        SessionLogger(args.log).log_answer(answer)
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    """Multi-turn chat: one question per stdin line, one shared session."""
    responder = _make_responder(args, with_memory=True)
    logger = SessionLogger(args.log) if args.log else None
    for line in sys.stdin:
        question = line.strip()
        if not question:
            continue
        answer = responder.chat(args.session, question)
        print(f"Q: {question}")
        _print_answer(answer)
        print()
        if logger:
            logger.log_answer(answer)
    stats = responder.handoff_queue.stats()
    print(f"[handoff queue: waiting={stats['waiting']} breached={stats['breached']}]")
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    index = _build_index_from_kb(args.kb, max_chars=args.max_chars)
    saved = index.save(args.out)
    stats = index.stats()
    print(f"Indexed {stats['documents']} documents, {stats['chunks']} chunks, "
          f"{stats['terms']} terms -> {saved}")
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
    ask.add_argument("--kb", help="Knowledge base directory (or use --index)")
    ask.add_argument("--index", help="Persisted incremental index JSON (see index command)")
    ask.add_argument("--session", help="Session id recorded on the answer / handoff ticket")
    ask.add_argument("--log", help="Optional JSONL session log to append to")
    ask.set_defaults(func=_cmd_ask)

    chat = sub.add_parser("chat", help="Multi-turn chat: questions from stdin, shared memory")
    chat.add_argument("--kb", help="Knowledge base directory (or use --index)")
    chat.add_argument("--index", help="Persisted incremental index JSON (see index command)")
    chat.add_argument("--session", default="cli-session", help="Session id for memory")
    chat.add_argument("--log", help="Optional JSONL session log to append to")
    chat.set_defaults(func=_cmd_chat)

    index_cmd = sub.add_parser("index", help="Build and persist an incremental index")
    index_cmd.add_argument("--kb", required=True, help="Knowledge base directory")
    index_cmd.add_argument("--out", required=True, help="Output index JSON path")
    index_cmd.add_argument("--max-chars", type=int, default=600)
    index_cmd.set_defaults(func=_cmd_index)

    stats = sub.add_parser("stats", help="Print analytics for a JSONL session log")
    stats.add_argument("--log", required=True)
    stats.set_defaults(func=_cmd_stats)
    return parser


def _validate_kb_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.command in ("ask", "chat") and not args.kb and not args.index:
        parser.error(f"{args.command} requires --kb or --index")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_kb_args(parser, args)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
