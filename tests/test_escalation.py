import unittest

from ai_support_agent_kit.escalation import check_escalation


class TestEscalation(unittest.TestCase):
    def test_low_confidence_escalates(self):
        decision = check_escalation("where is my order", confidence=0.01)
        self.assertTrue(decision.escalate)
        self.assertTrue(any(r.startswith("low_confidence") for r in decision.reasons))

    def test_high_confidence_plain_question_does_not_escalate(self):
        decision = check_escalation("where is my order", confidence=0.9)
        self.assertFalse(decision.escalate)

    def test_refund_intent_escalates(self):
        decision = check_escalation("I want a refund please", confidence=0.9)
        self.assertTrue(decision.escalate)
        self.assertTrue(any(r.startswith("refund_intent") for r in decision.reasons))

    def test_chinese_refund_escalates(self):
        decision = check_escalation("我要退款", confidence=0.9)
        self.assertTrue(decision.escalate)

    def test_sensitive_keyword_escalates(self):
        decision = check_escalation("I will file a complaint with the regulator", confidence=0.9)
        self.assertTrue(decision.escalate)
        self.assertTrue(any(r.startswith("sensitive_keyword") for r in decision.reasons))

    def test_negative_sentiment_escalates(self):
        decision = check_escalation("This service is terrible and unacceptable", confidence=0.9)
        self.assertTrue(decision.escalate)
        self.assertTrue(any(r.startswith("negative_sentiment") for r in decision.reasons))

    def test_compensation_escalates(self):
        decision = check_escalation("I demand compensation for the damage", confidence=0.9)
        self.assertTrue(decision.escalate)

    def test_empty_input_escalates(self):
        self.assertTrue(check_escalation("").escalate)


if __name__ == "__main__":
    unittest.main()
