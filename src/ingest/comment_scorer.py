"""
Comment Scorer — filters noise from Jira comments.

Scores each comment 0–10 based on diagnostic signal quality.
Only comments scoring ≥ 2 are included in the embed document.
"""
import re
from typing import Optional

GENERIC_PHRASES = {
    "working on it", "will update", "raised with team", "in progress",
    "investigating", "looking into", "thanks", "please see above",
    "as discussed", "noted", "acknowledged", "following up", "ping",
    "any update", "any updates", "please update", "update please",
    "checked", "done", "ok", "okay", "got it", "understood",
    "escalated", "assigned", "reassigned", "handed over",
}

STACK_TRACE_PATTERNS = [
    r"at \w+\.\w+\(",
    r"Traceback \(most recent",
    r"File \".*\.py\", line",
    r"NullPointerException",
    r"StackOverflowError",
    r"at \w+:\d+",
    r"Error: .+ at ",
]

FIX_KEYWORDS = [
    r"\bfixed\s+by\b", r"\bfixed\s+in\b", r"\bmerged\b", r"\bPR\s*#?\d+",
    r"\bpull request\b", r"\bcommit\s+[a-f0-9]{7,}\b", r"\bdeployed\b",
    r"\bhotfix\b", r"\bpatch\b", r"\brelease\s+v?[\d\.]+\b",
    r"\bresolved\s+by\b", r"\broot\s+cause\b", r"\bfix\s+applied\b",
]

ERROR_CODE_PATTERNS = [
    r"\bHTTP\s+[45]\d{2}\b",
    r"\b[A-Z]+Exception\b",
    r"\b[A-Z]+Error\b",
    r"\bNullPointer\b",
    r"\btimeout\b",
    r"\bconnection\s+refused\b",
    r"\b401\b|\b403\b|\b500\b|\b503\b",
]

TECHNICAL_PATTERNS = [
    r"https?://\S+",
    r"\b\d+\.\d+\.\d+\b",
    r"SELECT|INSERT|UPDATE|DELETE|FROM|WHERE",
    r"\bconfig\b|\bconfiguration\b",
    r"\btoken\b|\bcertificate\b|\bSSL\b|\bTLS\b",
]


def score_comment(text: str) -> int:
    if not text or len(text.split()) < 12:
        return 0
    normalized = text.strip().lower().rstrip(".")
    if normalized in GENERIC_PHRASES:
        return 0
    for pattern in STACK_TRACE_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return 10
    for pattern in FIX_KEYWORDS:
        if re.search(pattern, text, re.IGNORECASE):
            return 8
    for pattern in ERROR_CODE_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return 6
    for pattern in TECHNICAL_PATTERNS:
        if re.search(pattern, text):
            return 4
    if len(text.split()) >= 20:
        return 2
    return 0


def filter_comments(scored: list[tuple[int, str]], top_n: int = 3, min_score: int = 2) -> list[str]:
    eligible = [(s, t) for s, t in scored if s >= min_score]
    eligible.sort(key=lambda x: x[0], reverse=True)
    return [text for _, text in eligible[:top_n]]
