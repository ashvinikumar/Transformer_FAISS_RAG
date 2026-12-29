import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

INTENT_CATEGORIES: Tuple[str, ...] = (
    "ACCOUNT",
    "CANCEL",
    "CONTACT",
    "DELIVERY",
    "FEEDBACK",
    "INVOICE",
    "ORDER",
    "PAYMENT",
    "REFUND",
    "SHIPPING",
    "SUBSCRIPTION",
)

LABEL2ID: Dict[str, int] = {label: idx for idx, label in enumerate(INTENT_CATEGORIES)}
ID2LABEL: Dict[int, str] = {idx: label for label, idx in LABEL2ID.items()}

_PLACEHOLDER_RE = re.compile(r"\{\{\s*([^}]+?)\s*\}\}")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_ticket_text(text: str) -> str:
    """
    Standardize Bitext support-ticket templates, redact raw URLs/emails,
    and collapse whitespace prior to WordPiece tokenization.
    """
    cleaned = _URL_RE.sub("<URL>", text)
    cleaned = _EMAIL_RE.sub("<EMAIL>", cleaned)

    def _replace_slot(match: re.Match) -> str:
        slot = match.group(1).strip().upper().replace(" ", "_")
        return f"[{slot}]"

    cleaned = _PLACEHOLDER_RE.sub(_replace_slot, cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def compute_balanced_class_weights(label_ids: Sequence[int], num_classes: int = len(INTENT_CATEGORIES)) -> List[float]:
    """
    Compute inverse-frequency balanced class weights: N / (K * count_c)
    for class-imbalanced CrossEntropyLoss training.
    """
    counts = Counter(label_ids)
    total = len(label_ids)
    if total == 0:
        return [1.0] * num_classes

    weights: List[float] = []
    for cls_idx in range(num_classes):
        cls_count = counts.get(cls_idx, 0)
        if cls_count == 0:
            weights.append(1.0)
        else:
            weights.append(round(total / (num_classes * cls_count), 6))
    return weights
