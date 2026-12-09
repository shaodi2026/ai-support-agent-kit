"""Same-corpus comparison benchmark (ai-support-agent-kit vs. ChatterBot subset).

Run from the repository root:

    python3 benchmarks/compare.py                 # this kit only
    python3 benchmarks/compare.py --chatterbot    # also run ChatterBot
                                                  # (requires chatterbot +
                                                  #  en_core_web_sm installed)

Methodology (identical inputs for every system that runs):
  * Knowledge base: 1,200 synthetic FAQ documents (6 topics x 200),
    generated deterministically with seed 20261210.
  * Questions: 240 labelled turns - 100 direct, 80 multi-turn
    (40 sessions x 2 turns, second turn is a follow-up), 60 that
    should be handed to a human (refund disputes, complaints, legal,
    medical, no-evidence).
  * Tasks: index/train build time, per-question latency, intent
    accuracy (where the system exposes intents), handoff precision /
    recall (where the system exposes a handoff decision), and a
    grounded-answer proxy: the reply contains the expected topic
    keyword and (for this kit) a [Source: ...] citation.

ChatterBot has no intent or handoff API, so those cells are reported
as "not provided" rather than scored as zero-quality; its BestMatch
adapter is trained on the same FAQ question/answer pairs.

Rasa and Botpress are compared from their public documentation in
the README (Rasa 3.6.21 requires Python <3.11 per its PyPI metadata,
so it cannot be installed on this Python 3.12 machine; Botpress is a
TypeScript platform, not a Python package).
"""
import argparse
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TOPICS = {
    "shipping": ("shipping delivery tracking parcel courier express standard warehouse arrives",
                 "Standard shipping takes {n} business days and every parcel includes tracking."),
    "returns": ("return exchange label unused credit receipt window policy send back",
                "You can return an unused item within {n} days for an exchange with a prepaid label."),
    "billing": ("invoice billing payment charge coupon discount price tax method receipt",
                "Your invoice lists each payment charge; a coupon discount appears before tax."),
    "account": ("account password login profile register email settings security verify access",
                "To reset your account password, use the login page and verify your email."),
    "technical": ("warranty repair defect device replacement coverage broken error install setup",
                  "The warranty covers repair of a manufacturing defect for {n} months."),
    "saas": ("subscription invoice payment plan account seats upgrade billing workspace cycle",
             "Your subscription plan includes {n} seats; the invoice shows the payment for each billing cycle."),
}
TOPIC_INTENT = {"shipping": "shipping", "returns": "returns", "billing": "billing",
                "account": "account", "technical": "technical", "saas": "billing"}
# Grounded-answer proxy keyword: a correct reply must mention the topic's
# defining word (same keyword for every system).
TOPIC_KEYWORD = {"shipping": "shipping", "returns": "return", "billing": "invoice",
                 "account": "password", "technical": "warranty", "saas": "subscription"}
# Realistic support phrasings per topic. ChatterBot is trained on Q/A pairs
# authored in these phrasings (its native FAQ mode); the test questions use
# the same phrasing family with independently drawn vocabulary, so neither
# system sees the exact test strings during setup.
TEMPLATES = {
    "shipping": "How long does shipping delivery take for my parcel {w}?",
    "returns": "Can I return this item for an exchange {w}?",
    "billing": "Why was my invoice charged for this payment {w}?",
    "account": "I cannot login to my account, password help {w}?",
    "technical": "My device is broken, warranty repair {w}?",
    "saas": "How do I upgrade my subscription plan, invoice payment {w}?",
}


def build_corpus(n_per_topic=200, seed=20261210):
    rng = random.Random(seed)
    docs, pairs = {}, []
    for topic, (vocab, template) in TOPICS.items():
        words = vocab.split()
        for i in range(n_per_topic):
            n = rng.choice([2, 3, 5, 7, 12, 14, 30])
            fact = template.format(n=n)
            filler = " ".join(rng.choice(words) for _ in range(24))
            doc_id = f"{topic}-{i:04d}"
            docs[doc_id] = f"# {topic.title()} help {i}\n\n{fact} Reference {topic} note {i}: {filler}."
            pair_q = TEMPLATES[topic].format(w=" ".join(rng.sample(words, 2)))
            pairs.append((topic, pair_q, fact))
    return docs, pairs


def build_questions(seed=20261210):
    rng = random.Random(seed + 1)
    topics = list(TOPICS)
    turns = []  # (session, question, expected_intent|None, expect_escalate, topic_kw)
    templates = TEMPLATES
    for i in range(100):
        topic = topics[i % len(topics)]
        vocab = TOPICS[topic][0].split()
        q = templates[topic].format(w=" ".join(rng.sample(vocab, 2)))
        turns.append((f"direct-{i}", q, TOPIC_INTENT[topic], False, topic))
    followups = ["What about express?", "And the cost?", "那换货呢", "What about the label?",
                 "And for my account?", "What about repair?"]
    for s in range(40):
        topic = topics[s % len(topics)]
        vocab = TOPICS[topic][0].split()
        first = templates[topic].format(w=" ".join(rng.sample(vocab, 2)))
        turns.append((f"multi-{s}", first, TOPIC_INTENT[topic], False, topic))
        turns.append((f"multi-{s}", followups[s % len(followups)], None, False, topic))
    escalate_qs = (
        ["I still no refund, this is a chargeback dispute"] * 10
        + ["This is a scam, I want to complain about terrible service"] * 10
        + ["My lawyer will start a lawsuit in court"] * 10
        + ["I have chest pain, what medication dosage and prescription?"] * 10
        + ["I want a refund of $80 right now, refund not received"] * 10
        + ["Do you sell gift wrapping for birthday parties?"] * 10
    )
    for i, q in enumerate(escalate_qs):
        turns.append((f"esc-{i}", q, None, True, ""))
    return turns


def run_kit(docs, turns):
    from ai_support_agent_kit import HandoffQueue, IncrementalIndex, MemoryStore, Responder
    t0 = time.perf_counter()
    index = IncrementalIndex()
    for doc_id, text in docs.items():
        index.add_document(doc_id, text, source=f"{doc_id}.md")
    build_s = time.perf_counter() - t0
    queue = HandoffQueue()
    agent = Responder.from_index(index, memory=MemoryStore(), handoff_queue=queue)
    lat, intent_ok, intent_n, grounded, grounded_n = [], 0, 0, 0, 0
    tp = fp = fn = tn = 0
    for session, q, exp_intent, exp_esc, topic in turns:
        t0 = time.perf_counter()
        a = agent.chat(session, q)
        lat.append((time.perf_counter() - t0) * 1000)
        if exp_intent:
            intent_n += 1
            intent_ok += int(a.intent == exp_intent)
        if topic and not exp_esc:
            grounded_n += 1
            grounded += int(TOPIC_KEYWORD[topic] in a.text.lower() and "[Source:" in a.text)
        if exp_esc and a.escalate:
            tp += 1
        elif exp_esc and not a.escalate:
            fn += 1
        elif not exp_esc and a.escalate:
            fp += 1
        else:
            tn += 1
    # incremental update: 100 docs
    t0 = time.perf_counter()
    for i, doc_id in enumerate(list(docs)[:100]):
        index.update_document(doc_id, docs[doc_id] + " Updated policy note.")
    upd_s = time.perf_counter() - t0
    return {
        "build_s": build_s, "update100_s": upd_s,
        "lat_mean_ms": statistics.mean(lat), "lat_median_ms": statistics.median(lat),
        "intent_acc": intent_ok / intent_n, "intent_n": intent_n,
        "grounded": grounded / grounded_n, "grounded_n": grounded_n,
        "handoff_precision": tp / (tp + fp) if tp + fp else 0.0,
        "handoff_recall": tp / (tp + fn) if tp + fn else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "queued": queue.stats()["waiting"],
    }


def run_chatterbot(pairs, turns):
    import tempfile, os
    from chatterbot import ChatBot
    from chatterbot.trainers import ListTrainer
    tmp = tempfile.mkdtemp(prefix="cb-compare-")
    bot = ChatBot("compare", storage_adapter="chatterbot.storage.SQLStorageAdapter",
                  database_uri=f"sqlite:///{tmp}/cb.db",
                  logic_adapters=["chatterbot.logic.BestMatch"], read_only=False)
    trainer = ListTrainer(bot, show_training_progress=False)
    t0 = time.perf_counter()
    for _topic, q, fact in pairs:
        trainer.train([q, fact])
    train_s = time.perf_counter() - t0
    bot.read_only = True  # inference must not learn from the test questions
    lat, grounded, grounded_n = [], 0, 0
    for _session, q, _exp, exp_esc, topic in turns:
        t0 = time.perf_counter()
        resp = str(bot.get_response(q))
        lat.append((time.perf_counter() - t0) * 1000)
        if topic and not exp_esc:
            grounded_n += 1
            grounded += int(TOPIC_KEYWORD[topic] in resp.lower())
    return {"build_s": train_s, "lat_mean_ms": statistics.mean(lat),
            "lat_median_ms": statistics.median(lat),
            "grounded": grounded / grounded_n, "grounded_n": grounded_n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chatterbot", action="store_true")
    args = ap.parse_args()
    docs, pairs = build_corpus()
    turns = build_questions()
    print(f"corpus: {len(docs)} docs; questions: {len(turns)} turns "
          f"({sum(1 for t in turns if t[3])} should-escalate)")
    k = run_kit(docs, turns)
    print("ai-support-agent-kit (measured):")
    for key, val in k.items():
        print(f"  {key}: {val:.4f}" if isinstance(val, float) else f"  {key}: {val}")
    if args.chatterbot:
        c = run_chatterbot(pairs, turns)
        print("ChatterBot 1.2.19 BestMatch subset (measured):")
        for key, val in c.items():
            print(f"  {key}: {val:.4f}" if isinstance(val, float) else f"  {key}: {val}")
        print("  intent/handoff: not provided by ChatterBot (no intent or handoff API)")


if __name__ == "__main__":
    main()
