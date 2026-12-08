"""Rule-based ticket classification and priority scoring."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "refund": ["refund", "money back", "reimburse", "return", "exchange", "退款", "退钱", "退货"],
    "billing": ["bill", "billing", "invoice", "charged", "charge", "payment", "price",
                "discount", "coupon", "账单", "发票", "扣费", "付款", "优惠券"],
    "shipping": ["shipping", "delivery", "deliver", "tracking", "package", "parcel",
                 "arrive", "courier", "物流", "快递", "配送", "包裹", "到货", "运单"],
    "technical": ["error", "bug", "broken", "not working", "crash", "install", "setup",
                  "warranty", "repair", "defect", "故障", "报错", "保修", "维修", "坏了"],
    "account": ["account", "login", "password", "sign in", "register", "profile",
                "账号", "登录", "密码", "注册"],
}
# Checked in order so refund beats billing when both appear.
CATEGORY_ORDER = ["refund", "billing", "shipping", "technical", "account"]

URGENT_KEYWORDS = [
    "urgent", "asap", "immediately", "emergency", "right now", "today", "outage",
    "cannot login", "can't login", "locked out", "紧急", "立刻", "马上", "今天", "无法登录",
]
HIGH_KEYWORDS = [
    "complaint", "angry", "furious", "refund", "broken", "not working", "lost",
    "投诉", "退款", "丢失", "坏了",
]
LOW_KEYWORDS = [
    "how do i", "how to", "question", "inquiry", "suggestion", "feedback", "info",
    "咨询", "建议", "了解一下",
]

_AMOUNT_RE = re.compile(r"(?:[$¥￥]|usd|rmb|cny)?\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?:dollars?|yuan|usd|rmb|cny|元)?", re.I)
_CURRENCY_HINT = re.compile(r"[$¥￥]|\b(?:usd|rmb|cny|dollars?|yuan)\b|元", re.I)


@dataclass
class TicketClassification:
    category: str
    priority: str
    signals: list[str] = field(default_factory=list)


def _contains(text: str, keyword: str) -> bool:
    if re.search(r"[a-z]", keyword):
        return re.search(rf"\b{re.escape(keyword)}\b", text) is not None
    return keyword in text


def extract_amount(text: str) -> float | None:
    """Extract a monetary amount when a currency hint is present."""
    if not _CURRENCY_HINT.search(text):
        return None
    match = _AMOUNT_RE.search(text)
    if not match:
        return None
    try:
        return float(match.group(1).replace(",", ""))
    except ValueError:
        return None


def classify_ticket(text: str) -> TicketClassification:
    lowered = (text or "").lower()
    signals: list[str] = []
    category = "other"
    best_score = 0.0
    weights = {"refund": 2.5}  # A refund request outranks incidental billing words.
    for candidate in CATEGORY_ORDER:
        hits = [kw for kw in CATEGORY_KEYWORDS[candidate] if _contains(lowered, kw)]
        score = len(hits) * weights.get(candidate, 1.0)
        if hits and score > best_score:
            category = candidate
            best_score = score
            signals = [f"category:{candidate}:{kw}" for kw in hits]

    amount = extract_amount(text or "")
    if amount is not None:
        signals.append(f"amount:{amount:.2f}")

    urgent_hits = [kw for kw in URGENT_KEYWORDS if _contains(lowered, kw)]
    high_hits = [kw for kw in HIGH_KEYWORDS if _contains(lowered, kw)]
    low_hits = [kw for kw in LOW_KEYWORDS if _contains(lowered, kw)]

    if urgent_hits or (amount is not None and amount >= 500):
        priority = "urgent"
        signals.extend(f"urgent:{kw}" for kw in urgent_hits)
    elif high_hits or (amount is not None and amount >= 100):
        priority = "high"
        signals.extend(f"high:{kw}" for kw in high_hits)
    elif low_hits and not high_hits:
        priority = "low"
        signals.extend(f"low:{kw}" for kw in low_hits)
    else:
        priority = "normal"
    return TicketClassification(category=category, priority=priority, signals=signals)
