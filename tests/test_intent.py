import unittest

from ai_support_agent_kit.intent import (
    SENSITIVE_INTENTS,
    classify_intent,
    decide_handoff,
)


class TestClassifyIntent(unittest.TestCase):
    def test_shipping_intent_high_confidence(self):
        result = classify_intent("How long does standard shipping take?")
        self.assertEqual(result.intent, "shipping")
        self.assertGreaterEqual(result.confidence, 0.45)
        self.assertFalse(result.sensitive)

    def test_refund_intent(self):
        result = classify_intent("I want a refund for this order")
        self.assertEqual(result.intent, "refund")
        self.assertFalse(result.sensitive)

    def test_returns_intent_not_sensitive(self):
        result = classify_intent("Can I return an unused item and exchange it?")
        self.assertEqual(result.intent, "returns")
        self.assertFalse(result.sensitive)

    def test_refund_dispute_is_sensitive(self):
        result = classify_intent("My refund not received, I will file a chargeback")
        self.assertEqual(result.intent, "refund_dispute")
        self.assertTrue(result.sensitive)

    def test_complaint_is_sensitive(self):
        result = classify_intent("I want to file a complaint about this scam")
        self.assertEqual(result.intent, "complaint")
        self.assertTrue(result.sensitive)

    def test_legal_is_sensitive(self):
        result = classify_intent("My lawyer will start a lawsuit in court")
        self.assertEqual(result.intent, "legal")
        self.assertTrue(result.sensitive)

    def test_medical_is_sensitive(self):
        result = classify_intent("I have chest pain, what medication dosage?")
        self.assertEqual(result.intent, "medical")
        self.assertTrue(result.sensitive)

    def test_billing_intent(self):
        result = classify_intent("My invoice shows a double charge on my payment")
        self.assertEqual(result.intent, "billing")

    def test_technical_intent(self):
        result = classify_intent("The device stopped working, is warranty repair free?")
        self.assertEqual(result.intent, "technical")

    def test_account_intent(self):
        result = classify_intent("I forgot my password and cannot login to my account")
        self.assertEqual(result.intent, "account")

    def test_general_when_no_keywords(self):
        result = classify_intent("Do you sell gift wrapping for birthday parties?")
        self.assertEqual(result.intent, "general")
        self.assertEqual(result.confidence, 0.0)

    def test_empty_text_general(self):
        self.assertEqual(classify_intent("").intent, "general")
        self.assertEqual(classify_intent("   ").confidence, 0.0)

    def test_chinese_refund(self):
        result = classify_intent("我要退款，退钱给我")
        self.assertEqual(result.intent, "refund")

    def test_chinese_shipping(self):
        result = classify_intent("我的快递物流到哪里了")
        self.assertEqual(result.intent, "shipping")

    def test_chinese_complaint_sensitive(self):
        result = classify_intent("我要投诉你们，服务太差")
        self.assertEqual(result.intent, "complaint")
        self.assertTrue(result.sensitive)

    def test_confidence_bounds(self):
        for text in ["shipping", "refund refund refund", "hello", "xyz"]:
            result = classify_intent(text)
            self.assertGreaterEqual(result.confidence, 0.0)
            self.assertLess(result.confidence, 1.0)

    def test_competing_intents_lower_confidence(self):
        single = classify_intent("shipping delivery tracking")
        competing = classify_intent("shipping or refund or invoice or password")
        self.assertLess(competing.confidence, single.confidence)

    def test_more_evidence_raises_confidence(self):
        weak = classify_intent("shipping")
        strong = classify_intent("shipping delivery tracking parcel courier")
        self.assertGreater(strong.confidence, weak.confidence)

    def test_matched_keywords_reported(self):
        result = classify_intent("Where is my parcel tracking?")
        self.assertIn("tracking", result.matched)
        self.assertIn("parcel", result.matched)

    def test_scores_include_all_hits(self):
        result = classify_intent("shipping and refund")
        self.assertIn("shipping", result.scores)
        self.assertIn("refund", result.scores)

    def test_category_mapping(self):
        self.assertEqual(classify_intent("tracking my parcel").category, "shipping")
        self.assertEqual(classify_intent("return this item").category, "refund")
        self.assertEqual(classify_intent("unrelated words here").category, "other")

    def test_to_dict_shape(self):
        data = classify_intent("shipping delivery").to_dict()
        self.assertEqual(data["intent"], "shipping")
        self.assertIn("confidence", data)
        self.assertIn("sensitive", data)

    def test_sensitive_intents_set(self):
        self.assertEqual(SENSITIVE_INTENTS,
                         {"complaint", "refund_dispute", "legal", "medical"})


class TestDecideHandoff(unittest.TestCase):
    def test_sensitive_intent_handoffs(self):
        decision = decide_handoff(classify_intent("I will call my lawyer"))
        self.assertTrue(decision.handoff)
        self.assertTrue(any(r.startswith("sensitive_intent:legal")
                            for r in decision.reasons))

    def test_low_confidence_handoffs(self):
        decision = decide_handoff(classify_intent("something vague here"))
        self.assertTrue(decision.handoff)
        self.assertTrue(any(r.startswith("low_intent_confidence")
                            for r in decision.reasons))

    def test_confident_nonsensitive_no_handoff(self):
        decision = decide_handoff(
            classify_intent("How long does shipping delivery take?"),
            retrieval_confidence=0.5,
        )
        self.assertFalse(decision.handoff)
        self.assertEqual(decision.reasons, [])

    def test_low_retrieval_confidence_handoffs(self):
        decision = decide_handoff(
            classify_intent("How long does shipping delivery take?"),
            retrieval_confidence=0.01,
        )
        self.assertTrue(decision.handoff)
        self.assertTrue(any(r.startswith("low_retrieval_confidence")
                            for r in decision.reasons))

    def test_threshold_configurable(self):
        result = classify_intent("shipping")
        self.assertTrue(decide_handoff(result, threshold=0.99).handoff)
        self.assertFalse(decide_handoff(result, threshold=0.1).handoff)

    def test_invalid_threshold_raises(self):
        with self.assertRaises(ValueError):
            decide_handoff(classify_intent("shipping"), threshold=1.5)

    def test_bool_protocol(self):
        self.assertTrue(bool(decide_handoff(classify_intent("lawyer lawsuit"))))
        self.assertFalse(bool(decide_handoff(
            classify_intent("shipping delivery tracking"), retrieval_confidence=0.9)))


if __name__ == "__main__":
    unittest.main()
