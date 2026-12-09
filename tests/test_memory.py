import random
import unittest

from ai_support_agent_kit.memory import MemoryStore, extract_slots, is_followup


class FakeClock:
    def __init__(self, start=1000.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class TestMemoryBasics(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.store = MemoryStore(max_turns_per_session=3, max_sessions=5,
                                 ttl_seconds=600, clock=self.clock)

    def test_add_turn_creates_session(self):
        self.store.add_turn("s1", "How long does shipping take?", category="shipping")
        self.assertIn("s1", self.store)
        self.assertEqual(len(self.store), 1)

    def test_recent_turns_in_order(self):
        self.store.add_turn("s1", "first")
        self.store.add_turn("s1", "second")
        turns = self.store.recent_turns("s1")
        self.assertEqual([t.question for t in turns], ["first", "second"])

    def test_max_turns_trims_oldest(self):
        for i in range(6):
            self.store.add_turn("s1", f"q{i}")
        turns = self.store.recent_turns("s1")
        self.assertEqual([t.question for t in turns], ["q3", "q4", "q5"])

    def test_recent_turns_limit(self):
        for i in range(3):
            self.store.add_turn("s1", f"q{i}")
        self.assertEqual([t.question for t in self.store.recent_turns("s1", limit=2)],
                         ["q1", "q2"])

    def test_unknown_session_turns_empty(self):
        self.assertEqual(self.store.recent_turns("nope"), [])
        self.assertEqual(self.store.get_slots("nope"), {})

    def test_slots_extracted_from_question(self):
        self.store.add_turn("s1", "My order ORD-12345 cost $80, email me at a@b.com")
        slots = self.store.get_slots("s1")
        self.assertEqual(slots["order_id"], "ORD-12345")
        self.assertEqual(slots["amount"], 80.0)
        self.assertEqual(slots["email"], "a@b.com")

    def test_slots_persist_and_update_across_turns(self):
        self.store.add_turn("s1", "order ORD-11111 please")
        self.store.add_turn("s1", "actually order ORD-22222")
        self.assertEqual(self.store.get_slots("s1")["order_id"], "ORD-22222")

    def test_set_slot(self):
        self.store.set_slot("s1", "product", "headphones")
        self.assertEqual(self.store.get_slots("s1")["product"], "headphones")

    def test_phone_slot_extraction(self):
        slots = extract_slots("call me at 13912345678 please")
        self.assertEqual(slots["phone"], "13912345678")

    def test_extract_slots_empty(self):
        self.assertEqual(extract_slots(""), {})
        self.assertEqual(extract_slots("hello there"), {})

    def test_topic_is_last_category(self):
        self.store.add_turn("s1", "shipping?", category="shipping")
        self.store.add_turn("s1", "refund?", category="refund")
        self.assertEqual(self.store.context_summary("s1")["topic"], "refund")

    def test_context_summary_unknown_session(self):
        summary = self.store.context_summary("ghost")
        self.assertEqual(summary["turns"], 0)
        self.assertEqual(summary["topic"], "other")

    def test_clear_and_clear_all(self):
        self.store.add_turn("s1", "q")
        self.store.add_turn("s2", "q")
        self.assertTrue(self.store.clear("s1"))
        self.assertFalse(self.store.clear("s1"))
        self.assertEqual(self.store.clear_all(), 1)
        self.assertEqual(len(self.store), 0)

    def test_invalid_config_raises(self):
        with self.assertRaises(ValueError):
            MemoryStore(max_turns_per_session=0)
        with self.assertRaises(ValueError):
            MemoryStore(max_sessions=0)
        with self.assertRaises(ValueError):
            MemoryStore(ttl_seconds=0)


class TestFollowupResolution(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.store = MemoryStore(clock=self.clock)
        self.store.add_turn("s1", "How long does standard shipping take?",
                            category="shipping")

    def test_english_followup_expanded(self):
        resolved = self.store.resolve_query("s1", "What about express?")
        self.assertIn("shipping", resolved)
        self.assertIn("express", resolved)

    def test_chinese_followup_expanded(self):
        store = MemoryStore(clock=self.clock)
        store.add_turn("s9", "退货需要几天完成？", category="refund")
        resolved = store.resolve_query("s9", "那退款呢")
        self.assertNotEqual(resolved, "那退款呢")
        self.assertIn("退款", resolved)

    def test_standalone_question_unchanged(self):
        question = "How do I change my account password and login email address?"
        self.assertEqual(self.store.resolve_query("s1", question), question)

    def test_no_session_returns_original(self):
        self.assertEqual(self.store.resolve_query("ghost", "What about it?"),
                         "What about it?")
        self.assertEqual(self.store.resolve_query(None, "What about it?"),
                         "What about it?")

    def test_empty_question_unchanged(self):
        self.assertEqual(self.store.resolve_query("s1", ""), "")

    def test_is_followup_markers(self):
        self.assertTrue(is_followup("What about the express option?"))
        self.assertTrue(is_followup("And how much does it cost?"))
        self.assertTrue(is_followup("那退款呢"))
        self.assertTrue(is_followup("express?"))

    def test_is_followup_standalone_false(self):
        self.assertFalse(is_followup(
            "How do I reset my account password from the settings page?"))

    def test_topic_terms_from_recent_turn(self):
        terms = self.store.get_session("s1").topic_terms()
        self.assertIn("shipping", terms)
        self.assertIn("standard", terms)


class TestExpiryAndCapacity(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.store = MemoryStore(max_sessions=5, ttl_seconds=600, clock=self.clock)

    def test_session_expires_after_ttl(self):
        self.store.add_turn("s1", "q")
        self.clock.advance(601)
        self.assertNotIn("s1", self.store)
        self.assertEqual(self.store.resolve_query("s1", "What about it?"),
                         "What about it?")

    def test_active_session_not_expired(self):
        self.store.add_turn("s1", "q")
        self.clock.advance(500)
        self.store.add_turn("s1", "q2")
        self.clock.advance(500)
        self.assertIn("s1", self.store)

    def test_expire_returns_count(self):
        self.store.add_turn("s1", "q")
        self.clock.advance(300)
        self.store.add_turn("s2", "q")
        self.clock.advance(400)
        self.assertEqual(self.store.expire(), 1)
        self.assertEqual(self.store.session_ids(), ["s2"])

    def test_expiry_matches_naive_reference_randomized(self):
        rng = random.Random(42)
        store = MemoryStore(max_sessions=1000, ttl_seconds=600, clock=self.clock)
        last_active = {}
        for i in range(60):
            sid = f"s{i}"
            store.add_turn(sid, "question")
            last_active[sid] = self.clock.now
            self.clock.advance(rng.uniform(0, 120))
        now = self.clock.now
        expected_survivors = {sid for sid, t in last_active.items() if now - t <= 600}
        removed = store.expire()
        self.assertEqual(set(store.session_ids()), expected_survivors)
        self.assertEqual(removed, 60 - len(expected_survivors))

    def test_lru_eviction_at_capacity(self):
        for i in range(7):
            self.store.add_turn(f"s{i}", "q")
        self.assertEqual(len(self.store), 5)
        self.assertNotIn("s0", self.store)
        self.assertNotIn("s1", self.store)
        self.assertIn("s6", self.store)
        self.assertEqual(self.store.stats()["evicted_count"], 2)

    def test_recently_used_session_survives_eviction(self):
        for i in range(5):
            self.store.add_turn(f"s{i}", "q")
        self.store.add_turn("s0", "again")
        self.store.add_turn("s5", "new")
        self.assertIn("s0", self.store)
        self.assertNotIn("s1", self.store)

    def test_ttl_none_never_expires(self):
        store = MemoryStore(ttl_seconds=None, clock=self.clock)
        store.add_turn("s1", "q")
        self.clock.advance(10 ** 9)
        self.assertIn("s1", store)
        self.assertEqual(store.expire(), 0)

    def test_stats_counts(self):
        self.store.add_turn("s1", "q1")
        self.store.add_turn("s1", "q2")
        stats = self.store.stats()
        self.assertEqual(stats["sessions"], 1)
        self.assertEqual(stats["total_turns"], 2)
        self.assertEqual(stats["max_sessions"], 5)

    def test_serialization_roundtrip(self):
        self.store.add_turn("s1", "How long does shipping take? order ORD-99999",
                            category="shipping")
        restored = MemoryStore.from_dict(self.store.to_dict(), clock=self.clock)
        self.assertEqual(restored.get_slots("s1")["order_id"], "ORD-99999")
        resolved = restored.resolve_query("s1", "What about express?")
        self.assertIn("shipping", resolved)


if __name__ == "__main__":
    unittest.main()
