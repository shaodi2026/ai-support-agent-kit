"""Human-escalation rules: confidence, sensitive topics, sentiment, refund intent."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

SENSITIVE_KEYWORDS = [
    "complaint", "complain", "lawsuit", "lawyer", "legal action", "sue", "court",
    "compensation", "compensate", "fraud", "scam", "chargeback", "regulator",
    "投诉", "法律", "律师", "诉讼", "赔偿", "起诉", "法院", "欺诈", "举报",
]
REFUND_KEYWORDS = [
    "refund", "money back", "reimburse", "reimbursement",
    "退款", "退钱", "退货退款",
]
NEGATIVE_KEYWORDS = [
    "angry", "furious", "terrible", "awful", "horrible", "worst", "disgusting",
    "unacceptable", "outrageous", "hate", "stupid",
    "生气", "愤怒", "太差", "垃圾", "恶心", "不可接受", "失望透顶",
]
MEDICAL_KEYWORDS = [
    "diagnosis", "diagnose", "symptom", "chest pain", "medication", "dosage",
    "prescription", "medical advice", "sick", "fever", "allergic reaction",
    "诊断", "症状", "用药", "药物", "处方", "发烧", "过敏", "疼痛",
]
LEGAL_KEYWORDS = [
    "legal advice", "lawsuit", "lawyer", "sue you", "contract dispute", "liability",
    "法律意见", "律师", "诉讼", "合同纠纷", "起诉",
]


@dataclass
class EscalationDecision:
    escalate: bool
    reasons: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.escalate


def _matches(text: str, keywords: list[str]) -> list[str]:
    lowered = text.lower()
    found = []
    for keyword in keywords:
        if re.search(r"[a-z]", keyword):
            if re.search(rf"\b{re.escape(keyword)}\b", lowered):
                found.append(keyword)
        elif keyword in lowered:
            found.append(keyword)
    return found


def check_escalation(
    text: str,
    confidence: float | None = None,
    confidence_threshold: float = 0.08,
) -> EscalationDecision:
    """Decide whether a conversation must go to a human agent, with reasons."""
    reasons: list[str] = []
    if not text or not text.strip():
        return EscalationDecision(True, ["empty_input"])
    for keyword in _matches(text, MEDICAL_KEYWORDS):
        reasons.append(f"medical_topic:{keyword}")
    for keyword in _matches(text, LEGAL_KEYWORDS):
        reasons.append(f"legal_topic:{keyword}")
    for keyword in _matches(text, REFUND_KEYWORDS):
        reasons.append(f"refund_intent:{keyword}")
    for keyword in _matches(text, SENSITIVE_KEYWORDS):
        reasons.append(f"sensitive_keyword:{keyword}")
    for keyword in _matches(text, NEGATIVE_KEYWORDS):
        reasons.append(f"negative_sentiment:{keyword}")
    if confidence is not None and confidence < confidence_threshold:
        reasons.append(f"low_confidence:{confidence:.3f}")
    # De-duplicate while preserving order.
    seen: set[str] = set()
    unique = [r for r in reasons if not (r in seen or seen.add(r))]
    return EscalationDecision(bool(unique), unique)
