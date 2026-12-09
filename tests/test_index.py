import hashlib
import math
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from ai_support_agent_kit.index import IncrementalIndex
from ai_support_agent_kit.ingest import chunk_text
from ai_support_agent_kit.retrieval import tokenize

VOCAB = [
    "shipping", "delivery", "refund", "return", "warranty", "invoice",
    "password", "account", "tracking", "parcel", "exchange", "repair",
    "discount", "coupon", "payment", "order", "express", "standard",
    "days", "business", "support", "device", "broken", "charge",
]
QUERIES = [
    "shipping delivery days", "refund return exchange", "warranty repair device",
    "invoice payment charge", "password account login", "tracking parcel express",
    "discount coupon order", "standard business days", "broken device support",
    "nonexistent zzzqqq term",
]


def random_doc(rng, words=30):
    return " ".join(rng.choice(VOCAB) for _ in range(words)) + "."


def result_signature(results):
    return [(r.chunk.source, r.chunk.text, r.score, r.tfidf_score, r.vector_score)
            for r in results]


def naive_search(documents, query, top_k=3, max_chars=600, vector_dim=256):
    """Brute-force reference: rebuild everything from raw documents, scan all."""
    chunks = []
    for doc_id in sorted(documents):
        entry = documents[doc_id]
        text = entry["text"] if isinstance(entry, dict) else entry
        source = entry.get("source", doc_id) if isinstance(entry, dict) else doc_id
        for piece in chunk_text(text, max_chars=max_chars):
            chunks.append((doc_id, source, piece))
    token_lists = [tokenize(piece) for _, _, piece in chunks]
    n = len(chunks)
    df = Counter()
    for tokens in token_lists:
        df.update(set(tokens))

    def idf(term):
        return math.log((1 + n) / (1 + df.get(term, 0))) + 1.0

    def tfidf(tokens):
        if not tokens:
            return {}
        counts = Counter(tokens)
        return {t: (c / len(tokens)) * idf(t) for t, c in counts.items()}

    def hashvec(tokens):
        vector = [0.0] * vector_dim
        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % vector_dim
            vector[idx] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector] if norm else vector

    def cosine(a, b):
        if not a or not b:
            return 0.0
        dot = sum(v * b.get(t, 0.0) for t, v in a.items())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    query_tokens = tokenize(query)
    if not query_tokens:
        return []
    query_tfidf = tfidf(query_tokens)
    query_hash = hashvec(query_tokens)
    query_terms = set(query_tokens)
    scored = []
    for (doc_id, source, piece), tokens in zip(chunks, token_lists):
        if not (query_terms & set(tokens)):
            continue
        t_score = cosine(query_tfidf, tfidf(tokens))
        v_score = max(0.0, sum(x * y for x, y in zip(query_hash, hashvec(tokens))))
        combined = 0.6 * t_score + 0.4 * v_score
        if combined > 0:
            scored.append((doc_id, source, piece, round(combined, 6),
                           round(t_score, 6), round(v_score, 6)))
    scored.sort(key=lambda item: (-item[3], item[0], item[2]))
    return scored[:top_k]


class TestIndexBasics(unittest.TestCase):
    def setUp(self):
        self.index = IncrementalIndex()
        self.index.add_document("shipping", "Standard shipping takes 3 to 5 business days.",
                                source="shipping.md")
        self.index.add_document("returns", "Return unused items within 30 days for exchange.",
                                source="returns.md")

    def test_search_finds_relevant(self):
        results = self.index.search("how long does shipping take")
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.source, "shipping.md")

    def test_search_ranking(self):
        results = self.index.search("return exchange unused item")
        self.assertEqual(results[0].chunk.source, "returns.md")

    def test_empty_index_search(self):
        self.assertEqual(IncrementalIndex().search("shipping"), [])

    def test_empty_query_search(self):
        self.assertEqual(self.index.search(""), [])
        self.assertEqual(self.index.search("!!!"), [])

    def test_no_match_search(self):
        self.assertEqual(self.index.search("zzzqqq nonexistent"), [])

    def test_top_k_validation(self):
        with self.assertRaises(ValueError):
            self.index.search("shipping", top_k=0)

    def test_top_k_limits_results(self):
        for i in range(6):
            self.index.add_document(f"extra{i}", f"shipping delivery note {i}")
        self.assertLessEqual(len(self.index.search("shipping", top_k=2)), 2)

    def test_add_duplicate_raises(self):
        with self.assertRaises(ValueError):
            self.index.add_document("shipping", "again")

    def test_update_unknown_raises(self):
        with self.assertRaises(KeyError):
            self.index.update_document("ghost", "text")

    def test_remove_unknown_raises(self):
        with self.assertRaises(KeyError):
            self.index.remove_document("ghost")

    def test_update_changes_results(self):
        self.index.update_document("shipping", "Express courier arrives overnight.")
        self.assertEqual(self.index.search("standard business"), [])
        results = self.index.search("courier overnight")
        self.assertEqual(results[0].chunk.source, "shipping.md")

    def test_remove_removes_results(self):
        self.index.remove_document("returns")
        self.assertEqual(self.index.search("return exchange"), [])
        self.assertNotIn("returns", self.index)

    def test_update_to_empty_text(self):
        count = self.index.update_document("shipping", "")
        self.assertEqual(count, 0)
        self.assertEqual(self.index.search("shipping business"), [])

    def test_stats_and_counts(self):
        stats = self.index.stats()
        self.assertEqual(stats["documents"], 2)
        self.assertEqual(stats["chunks"], 2)
        self.assertGreater(stats["terms"], 5)
        self.assertEqual(self.index.document_frequency("shipping"), 1)

    def test_document_frequency_after_remove(self):
        self.index.add_document("third", "shipping shipping shipping")
        self.assertEqual(self.index.document_frequency("shipping"), 2)
        self.index.remove_document("third")
        self.assertEqual(self.index.document_frequency("shipping"), 1)

    def test_incremental_touches_only_changed_doc(self):
        index = IncrementalIndex()
        for i in range(50):
            index.add_document(f"doc{i}", f"shipping policy number {i} delivery days")
        index.update_document("doc25", "warranty repair information")
        self.assertLessEqual(index.last_op_chunks_touched, 2)
        self.assertEqual(index.chunk_count, 50)

    def test_multi_chunk_document(self):
        long_text = "# Guide\n\n" + ("Shipping delivery tracking details. " * 60)
        index = IncrementalIndex(max_chars=200)
        count = index.add_document("guide", long_text)
        self.assertGreater(count, 3)
        self.assertTrue(index.search("tracking details"))

    def test_chinese_search(self):
        index = IncrementalIndex()
        index.add_document("zh", "退货审核通过后退款将在三个工作日内返回。", source="zh.md")
        results = index.search("退款几天")
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.source, "zh.md")

    def test_search_deterministic(self):
        first = result_signature(self.index.search("shipping days"))
        second = result_signature(self.index.search("shipping days"))
        self.assertEqual(first, second)

    def test_to_retriever_compatibility(self):
        retriever = self.index.to_retriever()
        results = retriever.search("shipping days")
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.source, "shipping.md")

    def test_chunks_sorted_by_doc(self):
        index = IncrementalIndex()
        index.add_document("b-doc", "bravo shipping")
        index.add_document("a-doc", "alpha shipping")
        self.assertEqual([c.metadata["doc_id"] for c in index.chunks()],
                         ["a-doc", "b-doc"])


class TestIndexPersistence(unittest.TestCase):
    def test_save_load_roundtrip(self):
        index = IncrementalIndex()
        index.add_document("shipping", "Standard shipping takes 3 to 5 business days.",
                           source="shipping.md")
        index.add_document("returns", "Return unused items within 30 days.",
                           source="returns.md")
        before = result_signature(index.search("shipping days"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.json"
            index.save(path)
            loaded = IncrementalIndex.load(path)
        self.assertEqual(result_signature(loaded.search("shipping days")), before)
        self.assertEqual(loaded.document_ids(), ["returns", "shipping"])

    def test_load_preserves_config(self):
        index = IncrementalIndex(max_chars=300, vector_dim=64)
        index.add_document("a", "shipping text")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "i.json"
            index.save(path)
            loaded = IncrementalIndex.load(path)
        self.assertEqual(loaded.max_chars, 300)
        self.assertEqual(loaded.vector_dim, 64)

    def test_load_bad_version_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text('{"format_version": 99, "documents": []}', encoding="utf-8")
            with self.assertRaises(ValueError):
                IncrementalIndex.load(path)

    def test_loaded_index_still_incremental(self):
        index = IncrementalIndex()
        index.add_document("a", "shipping delivery")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "i.json"
            index.save(path)
            loaded = IncrementalIndex.load(path)
        loaded.add_document("b", "warranty repair")
        self.assertTrue(loaded.search("warranty"))
        loaded.remove_document("a")
        self.assertEqual(loaded.search("shipping"), [])


class TestIncrementalVsRebuild(unittest.TestCase):
    def assert_matches_rebuild(self, index):
        rebuilt = IncrementalIndex.rebuild(index.documents_snapshot())
        self.assertEqual(index.chunk_count, rebuilt.chunk_count)
        self.assertEqual(index.term_count, rebuilt.term_count)
        for query in QUERIES:
            self.assertEqual(
                result_signature(index.search(query, top_k=5)),
                result_signature(rebuilt.search(query, top_k=5)),
                f"query={query!r}",
            )

    def test_simple_add_update_remove_matches_rebuild(self):
        index = IncrementalIndex()
        index.add_document("a", "shipping delivery days standard")
        index.add_document("b", "refund return exchange policy")
        index.update_document("a", "express shipping overnight courier")
        index.add_document("c", "warranty repair broken device")
        index.remove_document("b")
        self.assert_matches_rebuild(index)

    def test_random_operations_match_rebuild(self):
        for seed in (1, 2, 3):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                index = IncrementalIndex()
                live = {}
                for step in range(60):
                    op = rng.random()
                    doc_id = f"doc{rng.randrange(12)}"
                    if op < 0.45 and doc_id not in live:
                        text = random_doc(rng)
                        index.add_document(doc_id, text, source=f"{doc_id}.md")
                        live[doc_id] = text
                    elif op < 0.8 and doc_id in live:
                        text = random_doc(rng)
                        index.update_document(doc_id, text)
                        live[doc_id] = text
                    elif doc_id in live:
                        index.remove_document(doc_id)
                        del live[doc_id]
                self.assert_matches_rebuild(index)

    def test_random_operations_match_naive_brute_force(self):
        rng = random.Random(99)
        index = IncrementalIndex()
        live = {}
        for step in range(40):
            doc_id = f"doc{rng.randrange(8)}"
            if doc_id in live and rng.random() < 0.3:
                index.remove_document(doc_id)
                del live[doc_id]
            elif doc_id in live:
                text = random_doc(rng)
                index.update_document(doc_id, text)
                live[doc_id] = text
            else:
                text = random_doc(rng)
                index.add_document(doc_id, text, source=f"{doc_id}.md")
                live[doc_id] = text
        snapshot = index.documents_snapshot()
        for query in QUERIES:
            expected = naive_search(snapshot, query, top_k=5)
            actual = index.search(query, top_k=5)
            self.assertEqual(len(actual), len(expected), f"query={query!r}")
            for got, want in zip(actual, expected):
                self.assertEqual(got.chunk.source, want[1])
                self.assertEqual(got.chunk.text, want[2])
                self.assertAlmostEqual(got.score, want[3], places=6)
                self.assertAlmostEqual(got.tfidf_score, want[4], places=6)
                self.assertAlmostEqual(got.vector_score, want[5], places=6)

    def test_idf_shift_after_add_matches_rebuild(self):
        index = IncrementalIndex()
        index.add_document("a", "shipping delivery standard days")
        before = index.search("shipping")[0].score
        for i in range(10):
            index.add_document(f"s{i}", "shipping shipping shipping")
        after = index.search("shipping")[0].score
        self.assertNotEqual(before, after)
        self.assert_matches_rebuild(index)

    def test_rebuild_classmethod_from_plain_dict(self):
        rebuilt = IncrementalIndex.rebuild({"x": "shipping days", "y": "refund policy"})
        self.assertEqual(rebuilt.document_ids(), ["x", "y"])
        self.assertTrue(rebuilt.search("shipping"))


if __name__ == "__main__":
    unittest.main()
