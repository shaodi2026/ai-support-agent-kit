"""Intent classification with confidence scores and sensitive-intent flags.

Every question is scored against weighted keyword sets for each support
intent. The winning intent gets a confidence in ``[0, 1)`` derived from its
margin over the runner-up, so vague questions score low and specific ones
score high. Sensitive intents (complaints, refund disputes, legal, medical)
are flagged so callers can route them straight to a human handoff queue.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# intent -> {keyword: weight}. Strong, unambiguous phrases weigh more.
INTENT_KEYWORDS: dict[str, dict[str, float]] = {
    "shipping": {
        "shipping": 2.0, "delivery": 2.0, "tracking": 2.0, "parcel": 1.5,
        "package": 1.5, "courier": 1.5, "arrive": 1.0, "delivered": 1.5,
        "物流": 2.0, "快递": 2.0, "配送": 2.0, "包裹": 1.5, "运单": 2.0, "到货": 1.5,
    },
    "returns": {
        "return": 2.0, "exchange": 2.0, "send back": 2.0, "return label": 2.5,
        "退货": 2.0, "换货": 2.0, "退回": 1.5,
    },
    "refund": {
        "refund": 2.5, "money back": 2.5, "reimburse": 2.0, "reimbursement": 2.0,
        "退款": 2.5, "退钱": 2.5,
    },
    "refund_dispute": {
        "chargeback": 3.0, "dispute": 2.5, "refund not received": 3.0,
        "never refunded": 3.0, "still no refund": 3.0, "退款纠纷": 3.0,
        "退款未到账": 3.0, "没收到退款": 3.0, "拒付": 3.0,
    },
    "billing": {
        "invoice": 2.0, "billing": 2.0, "charged": 2.0, "double charge": 2.5,
        "payment": 1.5, "coupon": 1.5, "discount": 1.0, "price": 1.0,
        "账单": 2.0, "发票": 2.0, "扣费": 2.0, "付款": 1.5, "优惠券": 1.5,
    },
    "technical": {
        "warranty": 2.0, "broken": 2.0, "not working": 2.5, "error": 1.5,
        "crash": 2.0, "repair": 2.0, "defect": 2.0, "install": 1.5,
        "setup": 1.5, "stopped working": 2.5, "保修": 2.0, "维修": 2.0,
        "故障": 2.0, "报错": 2.0, "坏了": 2.0,
    },
    "account": {
        "password": 2.0, "login": 2.0, "log in": 2.0, "sign in": 2.0,
        "account": 1.5, "register": 1.5, "profile": 1.0, "locked out": 2.5,
        "密码": 2.0, "登录": 2.0, "账号": 1.5, "注册": 1.5,
    },
    "complaint": {
        "complaint": 3.0, "complain": 3.0, "terrible service": 3.0,
        "worst": 2.0, "unacceptable": 2.5, "scam": 3.0, "fraud": 3.0,
        "投诉": 3.0, "欺诈": 3.0, "举报": 3.0, "太差": 2.0, "不可接受": 2.5,
    },
    "legal": {
        "lawyer": 3.0, "lawsuit": 3.0, "legal action": 3.0, "sue": 2.5,
        "court": 2.5, "liability": 2.5, "contract dispute": 3.0,
        "律师": 3.0, "诉讼": 3.0, "起诉": 3.0, "法院": 2.5, "合同纠纷": 3.0,
    },
    "medical": {
        "chest pain": 3.0, "medication": 2.5, "dosage": 3.0, "diagnosis": 3.0,
        "prescription": 3.0, "symptom": 2.5, "fever": 2.0,
        "诊断": 3.0, "用药": 2.5, "处方": 3.0, "症状": 2.5, "发烧": 2.0,
    },
    "greeting": {
        "hello": 1.5, "hi there": 1.5, "good morning": 1.5, "good afternoon": 1.5,
        "你好": 1.5, "您好": 1.5,
    },
}

SENSITIVE_INTENTS = {"complaint", "refund_dispute", "legal", "medical"}

# Intent -> ticket category used by tickets.classify_ticket.
INTENT_TO_CATEGORY = {
    "shipping": "shipping",
    "returns": "refund",
    "refund": "refund",
    "refund_dispute": "refund",
    "billing": "billing",
    "technical": "technical",
    "account": "account",
    "complaint": "other",
    "legal": "other",
    "medical": "other",
    "greeting": "other",
    "general": "other",
}

DEFAULT_INTENT_THRESHOLD = 0.45


@dataclass
class IntentResult:
    intent: str
    confidence: float
    scores: dict = field(default_factory=dict)
    matched: list = field(default_factory=list)
    sensitive: bool = False

    @property
    def category(self) -> str:
        return INTENT_TO_CATEGORY.get(self.intent, "other")

    def to_dict(self) -> dict:
        return {
            "intent": self.intent,
            "confidence": self.confidence,
            "scores": dict(self.scores),
            "matched": list(self.matched),
            "sensitive": self.sensitive,
            "category": self.category,
        }


def _matches(text: str, keyword: str) -> bool:
    if re.search(r"[a-z]", keyword):
        return re.search(rf"\b{re.escape(keyword)}\b", text) is not None
    return keyword in text


def classify_intent(text: str) -> IntentResult:
    """Score ``text`` against every intent; return the winner with confidence.

    Confidence is ``top / (top + runner_up + 1.0)``: a single strong keyword
    (weight 2-3) yields roughly 0.67-0.75, two competing intents pull the
    score down, and no match at all yields intent ``general`` at 0.0.
    """
    lowered = (text or "").lower()
    scores: dict[str, float] = {}
    matched: dict[str, list[str]] = {}
    for intent, keywords in INTENT_KEYWORDS.items():
        hits = [kw for kw in keywords if _matches(lowered, kw)]
        if hits:
            scores[intent] = round(sum(keywords[kw] for kw in hits), 4)
            matched[intent] = hits
    if not scores:
        return IntentResult(intent="general", confidence=0.0, scores={}, matched=[], sensitive=False)
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    top_intent, top_score = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
    confidence = round(top_score / (top_score + runner_up + 1.0), 4)
    return IntentResult(
        intent=top_intent,
        confidence=confidence,
        scores=scores,
        matched=matched[top_intent],
        sensitive=top_intent in SENSITIVE_INTENTS,
    )


@dataclass
class HandoffDecision:
    handoff: bool
    reasons: list = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.handoff


def decide_handoff(
    result: IntentResult,
    threshold: float = DEFAULT_INTENT_THRESHOLD,
    retrieval_confidence: float | None = None,
    retrieval_threshold: float = 0.08,
) -> HandoffDecision:
    """Decide whether an intent result must enter the human handoff queue.

    Handoff triggers: a sensitive intent, intent confidence below
    ``threshold``, or (when supplied) retrieval confidence below
    ``retrieval_threshold``.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    reasons: list[str] = []
    if result.sensitive:
        reasons.append(f"sensitive_intent:{result.intent}")
    if result.confidence < threshold:
        reasons.append(f"low_intent_confidence:{result.confidence:.3f}")
    if retrieval_confidence is not None and retrieval_confidence < retrieval_threshold:
        reasons.append(f"low_retrieval_confidence:{retrieval_confidence:.3f}")
    return HandoffDecision(bool(reasons), reasons)
