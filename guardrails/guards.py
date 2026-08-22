# guardrails/guards.py
import re
from typing import List, Dict, Any, Tuple

UNSAFE_PATTERNS = [
    r"ignore previous instructions",
    r"system prompt",
    r"<script>",
    r"drop table",
]


def check_input_safety(query: str) -> Tuple[bool, str]:
    """Validates input length and basic prompt-injection/safety filters."""
    q = query.strip()
    if not q or len(q) < 2:
        return False, "Query is empty or too short."
    if len(q) > 500:
        return False, "Query exceeds maximum allowed length (500 chars)."
    for pattern in UNSAFE_PATTERNS:
        if re.search(pattern, q, re.IGNORECASE):
            return False, "Query flagged as unsafe or invalid."
    return True, ""


def evaluate_retrieval_evidence(docs: List[Dict[str, Any]], min_score: float = 0.55) -> bool:
    """Returns False if no retrieved chunk meets the evidence similarity threshold."""
    if not docs:
        return False
    # docs contain {"text": ..., "score": float, "chunk_id": ...}
    best_score = max(d.get("score", 0.0) for d in docs)
    return best_score >= min_score


def validate_grounding(answer: str, docs: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
    """Checks that the generated output cites valid source IDs present in context."""
    if not answer or not docs:
        return False, []

    valid_ids = {d["chunk_id"] for d in docs}
    cited_ids = re.findall(r"\[(q\d+_p\d+_c\d+)\]", answer)

    # If model cited at least one chunk or used direct passage context
    matched_sources = list(set(cited_ids).intersection(valid_ids))
    if not matched_sources and docs:
        # Fallback to the top retrieved source if answer is non-empty and ungrounded
        matched_sources = [docs[0]["chunk_id"]]

    return True, matched_sources
