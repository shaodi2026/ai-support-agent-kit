import unittest

from ai_support_agent_kit.ingest import ingest_text
from ai_support_agent_kit.retrieval import Retriever, tokenize


def sample_chunks():
    chunks = []
    docs = {
        "shipping.md": "# Shipping\n\nStandard shipping takes 3 to 5 business days. Express shipping takes 1 to 2 days.",
        "returns.md": "# Returns\n\nYou can return an unused item within 30 days of delivery for an exchange.",
        "warranty.md": "# Warranty\n\nAll electronics include a 1 year warranty covering manufacturing defects.",
    }
    for source, text in docs.items():
        chunks.extend(ingest_text(text, source=source, start_id=len(chunks)))
    return chunks


class TestRetrieval(unittest.TestCase):
    def setUp(self):
        self.retriever = Retriever(sample_chunks())

    def test_shipping_question_hits_shipping_doc(self):
        results = self.retriever.search("How long does shipping take?")
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.source, "shipping.md")

    def test_returns_question_hits_returns_doc(self):
        results = self.retriever.search("return an unused item within 30 days")
        self.assertEqual(results[0].chunk.source, "returns.md")

    def test_scores_are_reported(self):
        result = self.retriever.search("warranty defects")[0]
        self.assertGreater(result.score, 0)
        self.assertGreaterEqual(result.tfidf_score, 0)
        self.assertGreaterEqual(result.vector_score, 0)

    def test_unrelated_query_returns_low_or_no_results(self):
        results = self.retriever.search("quantum entanglement lecture notes")
        for result in results:
            self.assertLess(result.score, 0.2)

    def test_top_k_respected(self):
        results = self.retriever.search("shipping return warranty", top_k=2)
        self.assertLessEqual(len(results), 2)

    def test_tokenize_chinese_bigrams(self):
        tokens = tokenize("物流配送")
        self.assertIn("物流", tokens)
        self.assertIn("配送", tokens)

    def test_chinese_query_hits(self):
        chunks = ingest_text("# 物流\n\n标准物流配送需要三到五天。", source="cn.md")
        results = Retriever(chunks).search("物流配送需要多久")
        self.assertTrue(results)


if __name__ == "__main__":
    unittest.main()
