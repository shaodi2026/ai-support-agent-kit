"""Performance benchmarks for ai-support-agent-kit v2.

Run from the repository root:  python3 benchmarks/bench.py

Measures, on a seeded synthetic corpus:
  1. indexing 5,000 documents (incremental adds),
  2. 1,000 search queries against the index,
  3. incrementally updating 100 documents,
  4. a full rebuild of the same 5,000 documents for comparison,
  5. handoff-queue throughput (enqueue + claim 1,000 tickets).

Everything is local and deterministic; timings are wall-clock on this
machine and will vary by hardware.
"""
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_support_agent_kit import HandoffQueue, IncrementalIndex

TOPICS = {
    "shipping": ["shipping", "delivery", "tracking", "parcel", "courier",
                 "express", "standard", "warehouse", "arrives", "days"],
    "returns": ["return", "exchange", "refund", "label", "unused",
                "credit", "items", "policy", "receipt", "window"],
    "warranty": ["warranty", "repair", "defect", "device", "replacement",
                 "coverage", "electronics", "damage", "support", "year"],
    "billing": ["invoice", "payment", "charge", "billing", "coupon",
                "discount", "price", "tax", "receipt", "method"],
    "account": ["account", "password", "login", "profile", "register",
                "email", "settings", "security", "verify", "access"],
}
FILLER = ["the", "our", "your", "within", "after", "before", "please",
          "note", "available", "online", "store", "customer", "service"]


def make_doc(rng: random.Random, topic: str, words: int = 60) -> str:
    vocab = TOPICS[topic] * 3 + FILLER
    sentences = []
    for _ in range(4):
        sentence = " ".join(rng.choice(vocab) for _ in range(words // 4))
        sentences.append(sentence.capitalize() + ".")
    return f"# {topic.title()} help\n\n" + " ".join(sentences)


def make_query(rng: random.Random) -> str:
    topic = rng.choice(list(TOPICS))
    return " ".join(rng.sample(TOPICS[topic], 3))


def timed(label, fn):
    start = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - start
    print(f"{label}: {elapsed:.3f}s")
    return elapsed, result


def main() -> None:
    rng = random.Random(20261210)
    topics = list(TOPICS)
    documents = {f"doc-{i:05d}": make_doc(rng, topics[i % len(topics)])
                 for i in range(5000)}
    queries = [make_query(rng) for _ in range(1000)]
    updates = {f"doc-{i:05d}": make_doc(rng, topics[(i + 1) % len(topics)])
               for i in range(0, 5000, 50)}

    index = IncrementalIndex()

    def build():
        for doc_id, text in documents.items():
            index.add_document(doc_id, text, source=f"{doc_id}.md")

    build_time, _ = timed("index 5,000 documents", build)
    print(f"  -> {index.chunk_count} chunks, {index.term_count} terms, "
          f"{build_time / 5000 * 1000:.3f} ms/doc")

    def run_queries():
        hits = 0
        for query in queries:
            hits += len(index.search(query, top_k=3))
        return hits

    query_time, hits = timed("1,000 queries (top_k=3)", run_queries)
    print(f"  -> {hits} results returned, {query_time / 1000 * 1000:.3f} ms/query")

    def run_updates():
        for doc_id, text in updates.items():
            index.update_document(doc_id, text)

    update_time, _ = timed("incremental update of 100 documents", run_updates)
    print(f"  -> {update_time / 100 * 1000:.3f} ms/doc, "
          f"last update touched {index.last_op_chunks_touched} chunk(s)")

    def rebuild():
        fresh = IncrementalIndex()
        for doc_id, text in documents.items():
            fresh.add_document(doc_id, text, source=f"{doc_id}.md")
        return fresh

    rebuild_time, _ = timed("full rebuild of 5,000 documents (comparison)", rebuild)
    print(f"  -> incremental 100-doc update is {rebuild_time / max(update_time, 1e-9):.1f}x "
          f"faster than rebuilding everything")

    queue = HandoffQueue()

    def queue_work():
        priorities = ["urgent", "high", "normal", "low"]
        for i in range(1000):
            queue.enqueue(f"ticket question {i}", priority=priorities[i % 4],
                          intent_confidence=(i % 10) / 10, session_id=f"s{i}")
        claimed = 0
        while queue.claim("bench-agent") is not None:
            claimed += 1
        return claimed

    queue_time, claimed = timed("handoff queue: enqueue + claim 1,000 tickets", queue_work)
    print(f"  -> claimed {claimed}, {queue_time / 1000 * 1000:.3f} ms/ticket")


if __name__ == "__main__":
    main()
