import json
import tempfile
import unittest
from pathlib import Path

from ai_support_agent_kit.analytics import SessionLogger, compute_stats, stats_from_file
from ai_support_agent_kit.ingest import ingest_text
from ai_support_agent_kit.responder import Responder


class TestAnalytics(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log_path = Path(self.tmp.name) / "sessions.jsonl"
        chunks = ingest_text(
            "# Shipping\n\nStandard shipping takes 3 to 5 business days.", source="shipping.md"
        )
        self.responder = Responder(chunks)

    def tearDown(self):
        self.tmp.cleanup()

    def test_log_writes_jsonl(self):
        logger = SessionLogger(self.log_path)
        logger.log_answer(self.responder.answer("How long does shipping take?"))
        lines = self.log_path.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0])
        self.assertEqual(record["type"], "interaction")
        self.assertIn("confidence", record)

    def test_stats_rates(self):
        logger = SessionLogger(self.log_path)
        logger.log_answer(self.responder.answer("How long does shipping take?"))
        logger.log_answer(self.responder.answer("Do you sell wedding cakes?"))
        stats = stats_from_file(self.log_path)
        self.assertEqual(stats["total_interactions"], 2)
        self.assertEqual(stats["escalated"], 1)
        self.assertEqual(stats["auto_resolution_rate"], 0.5)
        self.assertEqual(stats["escalation_rate"], 0.5)
        self.assertIn("shipping", stats["category_distribution"])

    def test_satisfaction_average(self):
        logger = SessionLogger(self.log_path)
        logger.log_answer(self.responder.answer("How long does shipping take?"), satisfaction=5)
        logger.record_satisfaction(3)
        stats = stats_from_file(self.log_path)
        self.assertEqual(stats["satisfaction_count"], 2)
        self.assertEqual(stats["average_satisfaction"], 4.0)

    def test_invalid_satisfaction_rejected(self):
        logger = SessionLogger(self.log_path)
        with self.assertRaises(ValueError):
            logger.record_satisfaction(9)

    def test_stats_for_missing_file(self):
        stats = stats_from_file(Path(self.tmp.name) / "missing.jsonl")
        self.assertEqual(stats["total_interactions"], 0)
        self.assertEqual(stats["auto_resolution_rate"], 0.0)
        self.assertIsNone(stats["average_satisfaction"])

    def test_compute_stats_average_confidence(self):
        stats = compute_stats([
            {"type": "interaction", "confidence": 0.4, "escalate": False, "category": "shipping"},
            {"type": "interaction", "confidence": 0.6, "escalate": True, "category": "refund"},
        ])
        self.assertEqual(stats["average_confidence"], 0.5)


if __name__ == "__main__":
    unittest.main()
