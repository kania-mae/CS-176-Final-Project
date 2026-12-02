"""Evaluation metrics: CER, WER, item precision/recall with fuzzy names, reconciliation-flag quality."""
import re
from difflib import SequenceMatcher


def edit_distance(a, b) -> int:
    """Levenshtein distance (substitutions + deletions + insertions) over strings or token lists."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate = (S + D + I) / N."""
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate on whitespace tokens."""
    ref, hyp = normalize_text(reference).split(), normalize_text(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def name_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


def match_items(predicted, truth, name_threshold: float = 0.75, price_tolerance: float = 0.01):
    """Greedy one-to-one matching: fuzzy name (>= threshold) AND exact price.

    predicted: parser items ({"Item", "Line Total"}); truth: ground truth ({"name", "line_total"}).
    Returns (true positives, false positives, false negatives).
    """
    used, tp = set(), 0
    for t in truth:
        best, best_score = None, 0.0
        for index, p in enumerate(predicted):
            if index in used or abs(float(p["Line Total"]) - float(t["line_total"])) > price_tolerance:
                continue
            score = name_similarity(p["Item"], t["name"])
            if score >= name_threshold and score > best_score:
                best, best_score = index, score
        if best is not None:
            used.add(best)
            tp += 1
    return tp, len(predicted) - tp, len(truth) - tp


def precision_recall(tp: int, fp: int, fn: int):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall
