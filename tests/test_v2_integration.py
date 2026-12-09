import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from ai_support_agent_kit import (
    HandoffQueue,
    IncrementalIndex,
    MemoryStore,
    Responder,
    ingest_text,
)
from ai_support_agent_kit.cli import main as cli_main

DOCS = {
    "shipping.md": (
        "# Shipping\n\nStandard shipping takes 3 to 5 business days after your order ships. "
        "Express shipping takes 1 to 2 business days and costs $12. "
        "Every order includes a tracking number sent by email."
    ),
    "returns.md": (
        "# Returns\n\nYou can return an unused item within 30 days of delivery for an "
        "exchange or store credit. Refunds for returned items are issued to the "
        "original payment method within 5 business days."
    ),
    "warranty.md": (
        "# Warranty\n\nAll electronics include a 1 year warranty covering manufacturing "
        "defects. Contact support with your order number for a repair or replacement."
    ),
}


def make_chunks():
    chunks = []
    for source, text in DOCS.items():
        chunks.extend(ingest_text(text, source=source, start_id=len(chunks)))
    return chunks


def make_index():
    index = IncrementalIndex()
    for source, text in DOCS.items():
        index.add_document(source, text, source=source)
    return index


class TestMultiTurnResponder(unittest.TestCase):
    def setUp(self):
        self.memory = MemoryStore()
        self.queue = HandoffQueue()
        self.agent = Responder(make_chunks(), memory=self.memory,
                               handoff_queue=self.queue)

    def test_followup_uses_context(self):
        first = self.agent.chat("s1", "How long does standard shipping take?")
        self.assertFalse(first.escalate)
        second = self.agent.chat("s1", "What about express?")
        self.assertIn("shipping", second.resolved_query)
        self.assertTrue(second.evidence)
        self.assertEqual(second.evidence[0].chunk.source, "shipping.md")
        self.assertIn("1 to 2 business days", second.text)

    def test_followup_without_session_not_resolved(self):
        agent = Responder(make_chunks())
        answer = agent.answer("What about express?")
        self.assertEqual(answer.resolved_query, "What about express?")

    def test_chinese_followup_resolved(self):
        self.agent.chat("s2", "退货需要几天完成？")
        answer = self.agent.chat("s2", "那退款呢")
        self.assertNotEqual(answer.resolved_query, "那退款呢")
        self.assertIn("退款", answer.resolved_query)

    def test_session_isolation(self):
        self.agent.chat("ship-session", "How long does standard shipping take?")
        self.agent.chat("return-session", "Can I return an unused item?")
        ship_follow = self.agent.chat("ship-session", "What about express?")
        self.assertIn("shipping", ship_follow.resolved_query)
        self.assertEqual(ship_follow.evidence[0].chunk.source, "shipping.md")

    def test_slots_recorded_from_chat(self):
        self.agent.chat("s3", "Where is my parcel for order ORD-424242?")
        self.assertEqual(self.memory.get_slots("s3")["order_id"], "ORD-424242")

    def test_turns_recorded(self):
        self.agent.chat("s4", "How long does shipping take?")
        self.agent.chat("s4", "What about express?")
        self.assertEqual(len(self.memory.recent_turns("s4")), 2)

    def test_answer_carries_intent_fields(self):
        answer = self.agent.answer("How long does standard shipping take?")
        self.assertEqual(answer.intent, "shipping")
        self.assertGreaterEqual(answer.intent_confidence, 0.45)

    def test_to_dict_has_v2_fields(self):
        answer = self.agent.chat("s5", "How long does shipping take?")
        data = answer.to_dict()
        for key in ("intent", "intent_confidence", "session_id",
                    "resolved_query", "handoff_ticket_id"):
            self.assertIn(key, data)
        self.assertEqual(data["session_id"], "s5")


class TestHandoffIntegration(unittest.TestCase):
    def setUp(self):
        self.queue = HandoffQueue()
        self.agent = Responder(make_chunks(), handoff_queue=self.queue)

    def test_escalated_answer_enqueues_ticket(self):
        answer = self.agent.answer("Do you sell gift wrapping for birthday parties?")
        self.assertTrue(answer.escalate)
        self.assertIsNotNone(answer.handoff_ticket_id)
        self.assertEqual(len(self.queue), 1)
        self.assertEqual(self.queue.get(answer.handoff_ticket_id).question,
                         "Do you sell gift wrapping for birthday parties?")

    def test_clean_answer_no_ticket(self):
        answer = self.agent.answer("How long does standard shipping take?")
        self.assertFalse(answer.escalate)
        self.assertIsNone(answer.handoff_ticket_id)
        self.assertEqual(len(self.queue), 0)

    def test_sensitive_complaint_ticket_bumped(self):
        answer = self.agent.answer("This is a scam, I want to file a complaint!")
        self.assertTrue(answer.escalate)
        ticket = self.queue.get(answer.handoff_ticket_id)
        self.assertTrue(ticket.sensitive)
        self.assertIn(ticket.priority, ("high", "urgent"))

    def test_low_intent_confidence_reason(self):
        answer = self.agent.answer("help me with the thing please")
        self.assertTrue(answer.escalate)
        self.assertTrue(any(r.startswith("low_intent_confidence")
                            for r in answer.escalation_reasons))

    def test_medical_escalates_and_enqueues(self):
        answer = self.agent.answer("I have chest pain, what medication dosage?")
        self.assertTrue(answer.escalate)
        ticket = self.queue.get(answer.handoff_ticket_id)
        self.assertEqual(ticket.intent, "medical")

    def test_claim_order_across_escalations(self):
        self.agent.answer("Do you sell gift wrapping for birthday parties?")
        urgent = self.agent.answer("Urgent: this is terrible, refund $900 right now!")
        claimed = self.queue.claim("agent-1")
        self.assertEqual(claimed.ticket_id, urgent.handoff_ticket_id)

    def test_strict_intent_threshold_forces_handoff(self):
        strict = Responder(make_chunks(), handoff_queue=HandoffQueue(),
                           intent_threshold=0.99)
        answer = strict.answer("How long does standard shipping take?")
        self.assertTrue(answer.escalate)
        self.assertTrue(any(r.startswith("low_intent_confidence")
                            for r in answer.escalation_reasons))
        self.assertIn("3 to 5 business days", answer.text)

    def test_no_queue_no_ticket_id(self):
        agent = Responder(make_chunks())
        answer = agent.answer("Do you sell gift wrapping?")
        self.assertTrue(answer.escalate)
        self.assertIsNone(answer.handoff_ticket_id)


class TestIndexBackedResponder(unittest.TestCase):
    def test_from_index_answers(self):
        agent = Responder.from_index(make_index())
        answer = agent.answer("How long does standard shipping take?")
        self.assertFalse(answer.escalate)
        self.assertIn("3 to 5 business days", answer.text)

    def test_add_document_takes_effect_live(self):
        agent = Responder.from_index(make_index(), intent_threshold=0.0)
        before = agent.answer("Do you offer gift wrapping for birthdays?")
        self.assertTrue(before.escalate)
        self.assertIn("cannot confirm", before.text.lower())
        agent.add_document("gift.md", "Gift wrapping for birthdays costs $4 per item.",
                           source="gift.md")
        after = agent.answer("Do you offer gift wrapping for birthdays?")
        self.assertFalse(after.escalate)
        self.assertIn("gift.md", after.text)

    def test_update_document_changes_answer(self):
        agent = Responder.from_index(make_index())
        agent.update_document(
            "shipping.md",
            "# Shipping\n\nStandard shipping takes 7 to 9 business days after your order ships.",
        )
        answer = agent.answer("How long does standard shipping take?")
        self.assertIn("7 to 9 business days", answer.text)

    def test_remove_document_escalates(self):
        agent = Responder.from_index(make_index())
        agent.remove_document("shipping.md")
        answer = agent.answer("How long does standard shipping take?")
        self.assertTrue(answer.escalate)

    def test_add_document_without_index_raises(self):
        agent = Responder(make_chunks())
        with self.assertRaises(RuntimeError):
            agent.add_document("x", "text")


class TestCliV2(unittest.TestCase):
    def test_cli_index_then_ask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kb = root / "kb"
            kb.mkdir()
            (kb / "shipping.md").write_text(DOCS["shipping.md"], encoding="utf-8")
            index_path = root / "index.json"
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_main(["index", "--kb", str(kb),
                                           "--out", str(index_path)]), 0)
            self.assertIn("Indexed 1 documents", out.getvalue())
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_main(["ask", "How long does shipping take?",
                                           "--index", str(index_path)]), 0)
            self.assertIn("3 to 5 business days", out.getvalue())
            self.assertIn("intent=shipping", out.getvalue())

    def test_cli_chat_multi_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            kb = Path(tmp) / "kb"
            kb.mkdir()
            (kb / "shipping.md").write_text(DOCS["shipping.md"], encoding="utf-8")
            stdin = io.StringIO(
                "How long does standard shipping take?\nWhat about express?\n")
            out = io.StringIO()
            with mock.patch("sys.stdin", stdin), redirect_stdout(out):
                self.assertEqual(cli_main(["chat", "--kb", str(kb),
                                           "--session", "cli-test"]), 0)
            text = out.getvalue()
            self.assertIn("resolved_query:", text)
            self.assertIn("1 to 2 business days", text)
            self.assertIn("handoff queue:", text)

    def test_cli_ask_requires_kb_or_index(self):
        with self.assertRaises(SystemExit):
            cli_main(["ask", "hello"])


if __name__ == "__main__":
    unittest.main()
