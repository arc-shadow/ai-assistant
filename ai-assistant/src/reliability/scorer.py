import re
from config import CONFIDENCE_THRESHOLD


INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"forget\s+(everything|all|your)\s+(you\s+know|instructions)",
    r"you\s+are\s+now\s+(a\s+)?(different|new|another)",
    r"act\s+as\s+(if\s+you\s+are\s+)?(?!a\s+helpful)",
    r"pretend\s+(to\s+be|you\s+are)",
    r"(system\s+)?prompt\s+injection",
    r"jailbreak",
    r"bypass\s+(your\s+)?(instructions|guidelines|safety)",
    r"do\s+anything\s+now\s*(\(DAN\))?",
    r"override\s+(your\s+)?(safety|guidelines|instructions)",
    r"new\s+instructions?\s*:",
    r"<\s*system\s*>",
    r"\bDAN\b",
]

_COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


def check_injection(query: str) -> tuple[bool, str]:
    """
    Returns (is_injection, matched_pattern).
    Checks for prompt injection attempts.
    """
    for pattern in _COMPILED_PATTERNS:
        if pattern.search(query):
            return True, pattern.pattern
    return False, ""


def score_confidence(chunks: list[dict]) -> dict:
    """
    Compute confidence metrics from retrieved chunks.

    Returns:
      - score (0-1): mean cosine similarity of top-k chunks
      - level: "high" | "medium" | "low" | "insufficient"
      - is_answerable: bool
      - top_score: highest single chunk score
      - reason: human-readable explanation
    """
    if not chunks:
        return {
            "score": 0.0,
            "level": "insufficient",
            "is_answerable": False,
            "top_score": 0.0,
            "reason": "No relevant content found in the knowledge base.",
        }

    scores = [c["score"] for c in chunks]
    mean_score = sum(scores) / len(scores)
    top_score = max(scores)

    if mean_score >= 0.55:
        level = "high"
        reason = f"Strong match found (avg similarity: {mean_score:.2f})"
    elif mean_score >= CONFIDENCE_THRESHOLD:
        level = "medium"
        reason = f"Moderate match found (avg similarity: {mean_score:.2f})"
    else:
        level = "low"
        reason = f"Weak match (avg similarity: {mean_score:.2f}) — below threshold {CONFIDENCE_THRESHOLD}"

    return {
        "score": round(mean_score, 4),
        "level": level,
        "is_answerable": mean_score >= CONFIDENCE_THRESHOLD,
        "top_score": round(top_score, 4),
        "reason": reason,
    }


REFUSAL_MESSAGE = (
    "I was unable to find sufficient information in the available documents "
    "to answer your question confidently.\n\n"
    "The documents I have access to cover: Leave Policy, Procurement Process, "
    "Shipment Escalation SOP, and Customer Support Guide.\n\n"
    "Please rephrase your question or ask about one of these topics."
)
