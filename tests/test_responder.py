import unittest

from ai_support_agent_kit.ingest import ingest_text
from ai_support_agent_kit.responder import AI_DISCLOSURE, Responder


def make_responder():
    chunks = ingest_text(
        "# Shipping\n\nStandard shipping takes 3 to 5 business days after your order ships.",
        source="shipping.md",
    )
    return Responder(chunks)


class TestResponder(unittest.TestCase):
    def test_answer_contains_evidence_citation(self):
        answer = make_responder().answer("How long does standard shipping take?")
        self.assertFalse(answer.escalate)
        self.assertIn("[Source: shipping.md#", answer.text)
        self.assertIn("3 to 5 business days", answer.text)
        self.assertTrue(answer.evidence)

    def test_answer_contains_ai_disclosure(self):
        answer = make_responder().answer("How long does standard shipping take?")
        self.assertIn("AI assistant", answer.text)
        self.assertTrue(answer.text.startswith(AI_DISCLOSURE))

    def test_no_evidence_does_not_fabricate(self):
        answer = make_responder().answer("Do you offer wedding catering menus?")
        self.assertTrue(answer.escalate)
        self.assertIn("cannot confirm", answer.text.lower())
        self.assertIn("human agent", answer.text.lower())
        self.assertNotIn("catering menus include", answer.text.lower())

    def test_medical_question_escalates_without_advice(self):
        answer = make_responder().answer("I have chest pain, what medication dosage should I take?")
        self.assertTrue(answer.escalate)
        self.assertTrue(any(r.startswith("medical_topic") for r in answer.escalation_reasons))
        self.assertNotIn("dosage", answer.text.lower().replace("what medication dosage", ""))

    def test_legal_question_escalates(self):
        answer = make_responder().answer("My lawyer will file a lawsuit, give me legal advice")
        self.assertTrue(answer.escalate)
        self.assertTrue(any(r.startswith("legal_topic") for r in answer.escalation_reasons))

    def test_empty_question_escalates(self):
        answer = make_responder().answer("   ")
        self.assertTrue(answer.escalate)
        self.assertIn("empty_input", answer.escalation_reasons)


if __name__ == "__main__":
    unittest.main()
