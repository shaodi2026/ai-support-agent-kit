import json
import random
import unittest

from ai_support_agent_kit.handoff import (
    AGING_CAP,
    AGING_PER_MINUTE,
    LOW_CONFIDENCE_BONUS,
    PRIORITY_BASE,
    SENSITIVE_BONUS,
    HandoffError,
    HandoffQueue,
)


class FakeClock:
    def __init__(self, start=1000.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def naive_effective_priority(ticket, now):
    """Independent recomputation of the documented priority formula."""
    base = PRIORITY_BASE[ticket.priority]
    bonus = SENSITIVE_BONUS if ticket.sensitive else 0.0
    bonus += LOW_CONFIDENCE_BONUS * max(0.0, 1.0 - ticket.intent_confidence)
    aging = min(AGING_CAP, AGING_PER_MINUTE * (max(0.0, now - ticket.created_at) / 60.0))
    return round(base + bonus + aging, 6)


class TestQueueBasics(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.queue = HandoffQueue(clock=self.clock)

    def test_enqueue_and_len(self):
        ticket = self.queue.enqueue("help", priority="normal")
        self.assertEqual(len(self.queue), 1)
        self.assertIn(ticket.ticket_id, self.queue)

    def test_urgent_served_first(self):
        self.queue.enqueue("low one", priority="low")
        urgent = self.queue.enqueue("urgent one", priority="urgent")
        self.queue.enqueue("normal one", priority="normal")
        self.assertEqual(self.queue.peek()[0].ticket_id, urgent.ticket_id)

    def test_fifo_within_same_priority(self):
        first = self.queue.enqueue("first", priority="normal", intent_confidence=0.5)
        second = self.queue.enqueue("second", priority="normal", intent_confidence=0.5)
        self.assertEqual([t.ticket_id for t in self.queue.waiting()],
                         [first.ticket_id, second.ticket_id])

    def test_claim_removes_from_pool(self):
        a = self.queue.enqueue("a", priority="high")
        b = self.queue.enqueue("b", priority="high")
        claimed = self.queue.claim("agent-1")
        self.assertEqual(claimed.ticket_id, a.ticket_id)
        self.assertEqual(len(self.queue), 1)
        claimed2 = self.queue.claim("agent-2")
        self.assertEqual(claimed2.ticket_id, b.ticket_id)
        self.assertNotEqual(claimed.ticket_id, claimed2.ticket_id)

    def test_claim_empty_returns_none(self):
        self.assertIsNone(self.queue.claim("agent-1"))

    def test_claim_ticket_specific(self):
        self.queue.enqueue("a", priority="urgent")
        b = self.queue.enqueue("b", priority="low")
        claimed = self.queue.claim_ticket(b.ticket_id, "agent-9")
        self.assertEqual(claimed.claimed_by, "agent-9")
        self.assertEqual(len(self.queue), 1)

    def test_double_claim_raises(self):
        ticket = self.queue.enqueue("a")
        self.queue.claim_ticket(ticket.ticket_id, "agent-1")
        with self.assertRaises(HandoffError):
            self.queue.claim_ticket(ticket.ticket_id, "agent-2")

    def test_claim_unknown_raises(self):
        with self.assertRaises(HandoffError):
            self.queue.claim_ticket(999, "agent-1")
        with self.assertRaises(HandoffError):
            self.queue.get(999)

    def test_empty_agent_raises(self):
        self.queue.enqueue("a")
        with self.assertRaises(ValueError):
            self.queue.claim("")

    def test_invalid_priority_raises(self):
        with self.assertRaises(ValueError):
            self.queue.enqueue("a", priority="whenever")

    def test_resolve_claimed(self):
        ticket = self.queue.enqueue("a")
        self.queue.claim("agent-1")
        resolved = self.queue.resolve(ticket.ticket_id)
        self.assertEqual(resolved.status, "resolved")
        self.assertIsNotNone(resolved.resolved_at)

    def test_double_resolve_raises(self):
        ticket = self.queue.enqueue("a")
        self.queue.resolve(ticket.ticket_id)
        with self.assertRaises(HandoffError):
            self.queue.resolve(ticket.ticket_id)

    def test_requeue_returns_to_pool_keeping_age(self):
        ticket = self.queue.enqueue("a", priority="normal")
        self.clock.advance(600)
        self.queue.claim("agent-1")
        self.queue.requeue(ticket.ticket_id)
        self.assertEqual(len(self.queue), 1)
        self.assertAlmostEqual(ticket.wait_seconds(self.clock.now), 600.0)
        self.assertIsNone(ticket.claimed_by)

    def test_requeue_waiting_raises(self):
        ticket = self.queue.enqueue("a")
        with self.assertRaises(HandoffError):
            self.queue.requeue(ticket.ticket_id)

    def test_dedupe_same_session_question(self):
        a = self.queue.enqueue("same question", session_id="s1")
        b = self.queue.enqueue("same question", session_id="s1")
        self.assertEqual(a.ticket_id, b.ticket_id)
        self.assertEqual(len(self.queue), 1)

    def test_dedupe_different_session_separate(self):
        self.queue.enqueue("same question", session_id="s1")
        self.queue.enqueue("same question", session_id="s2")
        self.assertEqual(len(self.queue), 2)

    def test_dedupe_off_creates_duplicates(self):
        queue = HandoffQueue(clock=self.clock, dedupe=False)
        queue.enqueue("same", session_id="s1")
        queue.enqueue("same", session_id="s1")
        self.assertEqual(len(queue), 2)

    def test_dedupe_ignores_claimed(self):
        a = self.queue.enqueue("same", session_id="s1")
        self.queue.claim("agent-1")
        b = self.queue.enqueue("same", session_id="s1")
        self.assertNotEqual(a.ticket_id, b.ticket_id)


class TestSlaAndPriority(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.queue = HandoffQueue(clock=self.clock)

    def test_sla_deadline_by_priority(self):
        urgent = self.queue.enqueue("u", priority="urgent")
        low = self.queue.enqueue("l", priority="low")
        self.assertEqual(urgent.sla_seconds, 300.0)
        self.assertEqual(low.sla_seconds, 14400.0)
        self.assertEqual(urgent.sla_deadline, urgent.created_at + 300.0)

    def test_sla_status_transitions(self):
        ticket = self.queue.enqueue("a", priority="urgent")
        self.assertEqual(ticket.sla_status(self.clock.now), "ok")
        self.clock.advance(250)
        self.assertEqual(ticket.sla_status(self.clock.now), "at_risk")
        self.clock.advance(100)
        self.assertEqual(ticket.sla_status(self.clock.now), "breached")

    def test_wait_freezes_at_claim(self):
        ticket = self.queue.enqueue("a")
        self.clock.advance(120)
        self.queue.claim("agent-1")
        self.clock.advance(10000)
        self.assertAlmostEqual(ticket.wait_seconds(self.clock.now), 120.0)

    def test_sensitive_bonus_outranks(self):
        plain = self.queue.enqueue("plain", priority="normal", intent_confidence=1.0)
        sensitive = self.queue.enqueue("sensitive", priority="normal",
                                       intent_confidence=1.0, sensitive=True)
        self.assertEqual(self.queue.peek()[0].ticket_id, sensitive.ticket_id)
        self.assertGreater(sensitive.effective_priority(self.clock.now),
                           plain.effective_priority(self.clock.now))

    def test_low_confidence_bonus(self):
        confident = self.queue.enqueue("c", priority="normal", intent_confidence=1.0)
        unsure = self.queue.enqueue("u", priority="normal", intent_confidence=0.0)
        self.assertEqual(self.queue.peek()[0].ticket_id, unsure.ticket_id)

    def test_aging_raises_priority_and_caps(self):
        ticket = self.queue.enqueue("a", priority="low", intent_confidence=1.0)
        start = ticket.effective_priority(self.clock.now)
        self.clock.advance(3600)
        aged = ticket.effective_priority(self.clock.now)
        self.assertGreater(aged, start)
        self.clock.advance(3600 * 10)
        self.assertEqual(ticket.effective_priority(self.clock.now), aged)

    def test_old_normal_eventually_beats_new_high(self):
        old = self.queue.enqueue("old", priority="normal", intent_confidence=1.0)
        self.clock.advance(3600)
        self.queue.enqueue("new high", priority="high", intent_confidence=1.0)
        # old: 40 + 30 aging cap = 70; new high: 70 -> FIFO tie-break, old first
        self.assertEqual(self.queue.peek()[0].ticket_id, old.ticket_id)


class TestExportStatsAndRandomizedOrder(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.queue = HandoffQueue(clock=self.clock, dedupe=False)

    def test_export_fields_and_order(self):
        self.queue.enqueue("low", priority="low")
        self.queue.enqueue("urgent", priority="urgent", reasons=["sensitive_intent:legal"])
        exported = self.queue.export()
        self.assertEqual(exported[0]["question"], "urgent")
        self.assertEqual(exported[0]["reasons"], ["sensitive_intent:legal"])
        self.assertIn("sla_status", exported[0])
        self.assertIn("effective_priority", exported[0])
        self.assertIn("wait_seconds", exported[0])

    def test_export_json_parseable(self):
        self.queue.enqueue("a")
        parsed = json.loads(self.queue.export_json())
        self.assertEqual(len(parsed), 1)

    def test_export_include_finished(self):
        a = self.queue.enqueue("a")
        self.queue.enqueue("b")
        self.queue.resolve(a.ticket_id)
        self.assertEqual(len(self.queue.export()), 1)
        self.assertEqual(len(self.queue.export(include_finished=True)), 2)

    def test_stats(self):
        self.queue.enqueue("u", priority="urgent")
        self.queue.enqueue("n", priority="normal")
        self.clock.advance(400)
        stats = self.queue.stats()
        self.assertEqual(stats["waiting"], 2)
        self.assertEqual(stats["breached"], 1)
        self.assertEqual(stats["oldest_wait_seconds"], 400.0)
        self.assertEqual(stats["next_ticket_id"], 1)

    def test_waiting_order_matches_naive_sort_randomized(self):
        rng = random.Random(2026)
        tickets = []
        for i in range(80):
            ticket = self.queue.enqueue(
                f"q{i}",
                priority=rng.choice(list(PRIORITY_BASE)),
                intent_confidence=round(rng.random(), 3),
                sensitive=rng.random() < 0.3,
            )
            tickets.append(ticket)
            self.clock.advance(rng.uniform(0, 300))
        now = self.clock.now
        expected = sorted(
            tickets,
            key=lambda t: (-naive_effective_priority(t, now), t.created_at, t.seq),
        )
        actual = self.queue.waiting(now=now)
        self.assertEqual([t.ticket_id for t in actual],
                         [t.ticket_id for t in expected])

    def test_claim_sequence_matches_naive_order_randomized(self):
        rng = random.Random(7)
        tickets = []
        for i in range(50):
            tickets.append(self.queue.enqueue(
                f"q{i}",
                priority=rng.choice(list(PRIORITY_BASE)),
                intent_confidence=round(rng.random(), 3),
                sensitive=rng.random() < 0.4,
            ))
            self.clock.advance(rng.uniform(0, 120))
        now = self.clock.now
        expected_ids = [t.ticket_id for t in sorted(
            tickets,
            key=lambda t: (-naive_effective_priority(t, now), t.created_at, t.seq),
        )]
        claimed_ids = []
        while True:
            ticket = self.queue.claim("agent-x")
            if ticket is None:
                break
            claimed_ids.append(ticket.ticket_id)
        self.assertEqual(claimed_ids, expected_ids)
        self.assertEqual(len(set(claimed_ids)), len(claimed_ids))

    def test_peek_n_validation(self):
        with self.assertRaises(ValueError):
            self.queue.peek(0)


if __name__ == "__main__":
    unittest.main()
