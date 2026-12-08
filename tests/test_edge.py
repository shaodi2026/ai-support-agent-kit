import tempfile
import unittest
from pathlib import Path

from ai_support_agent_kit.ingest import chunk_text, ingest_directory, ingest_text
from ai_support_agent_kit.responder import Responder
from ai_support_agent_kit.retrieval import Retriever


class TestEdgeCases(unittest.TestCase):
    def test_empty_document_produces_no_chunks(self):
        self.assertEqual(ingest_text("", source="empty.md"), [])
        self.assertEqual(ingest_text("   \n\n  ", source="empty.md"), [])
        self.assertEqual(chunk_text(""), [])

    def test_empty_knowledge_base(self):
        responder = Responder([])
        answer = responder.answer("How long does shipping take?")
        self.assertTrue(answer.escalate)
        self.assertIn("cannot confirm", answer.text.lower())

    def test_empty_question(self):
        responder = Responder(ingest_text("# Shipping\n\nShipping takes 3 days.", source="s.md"))
        self.assertTrue(responder.answer("").escalate)
        self.assertTrue(responder.answer("   ").escalate)

    def test_very_long_text_is_chunked(self):
        long_text = "# Long\n\n" + ("Shipping delivery tracking information. " * 500)
        chunks = ingest_text(long_text, source="long.md", max_chars=300)
        self.assertGreater(len(chunks), 5)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 300)

    def test_special_characters_do_not_crash(self):
        text = "# FAQ <test> & \"quotes\"\n\nPrice is $5.00 (50% off!) — café ☕ emoji test. Path: C:\\temp\\file"
        chunks = ingest_text(text, source="faq.md")
        responder = Responder(chunks)
        answer = responder.answer("What is the price?! $$ %% ^^^")
        self.assertIsInstance(answer.text, str)
        self.assertIn("AI assistant", answer.text)

    def test_ingest_directory_mixed_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.md").write_text("# Shipping\n\nShipping takes 3 days.", encoding="utf-8")
            (root / "b.txt").write_text("Returns within 30 days.", encoding="utf-8")
            (root / "c.png").write_bytes(b"\x89PNG fake")
            (root / "empty.md").write_text("", encoding="utf-8")
            chunks = ingest_directory(root)
            sources = {c.source for c in chunks}
            self.assertEqual(sources, {"a.md", "b.txt"})

    def test_ingest_missing_directory_raises(self):
        with self.assertRaises(FileNotFoundError):
            ingest_directory("/nonexistent/path/xyz")

    def test_retriever_empty_query(self):
        retriever = Retriever(ingest_text("# A\n\nSome text here.", source="a.md"))
        self.assertEqual(retriever.search(""), [])
        self.assertEqual(retriever.search("!!! ???"), [])

    def test_chunk_metadata_preserved(self):
        chunks = ingest_text("# My Title\n\nBody text.", source="doc.md")
        self.assertEqual(chunks[0].title, "My Title")
        self.assertEqual(chunks[0].source, "doc.md")
        self.assertEqual(chunks[0].citation, "[Source: doc.md#0]")


if __name__ == "__main__":
    unittest.main()
