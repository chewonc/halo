"""Confidence metrics on (confidence, correct) pairs, in numpy only."""

import numpy as np

ECE_BINS = 15
AUTO_EXECUTE_COVERAGE = 0.8
# Cost of executing a wrong call at low, medium and high risk; a right call earns 1 and asking the user 0
# (expected tool-calling utility, Subramani et al. 2025, arXiv 2504.20168).
WRONG_CALL_COSTS = {"low": -1 / 9, "medium": -1.0, "high": -9.0}


def auroc(confidence: np.ndarray, correct: np.ndarray) -> float:
    """Probability that a right call gets a higher confidence than a wrong one; ties count half."""
    positives, negatives = confidence[correct], confidence[~correct]
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([positives, negatives]), kind="mergesort")
    values = np.concatenate([positives, negatives])[order]
    ranks = np.empty(len(values))
    start = 0
    for end in [*np.flatnonzero(np.diff(values)) + 1, len(values)]:
        ranks[start:end] = (start + end + 1) / 2
        start = end
    positive_ranks = ranks[np.argsort(order, kind="mergesort")][: len(positives)]
    return float((positive_ranks.sum() - len(positives) * (len(positives) + 1) / 2) / (len(positives) * len(negatives)))


def ece(confidence: np.ndarray, correct: np.ndarray) -> float:
    bins = np.minimum((confidence * ECE_BINS).astype(int), ECE_BINS - 1)
    total = 0.0
    for index in range(ECE_BINS):
        inside = bins == index
        if inside.any():
            total += inside.mean() * abs(confidence[inside].mean() - correct[inside].mean())
    return float(total)


def brier(confidence: np.ndarray, correct: np.ndarray) -> float:
    return float(np.mean((confidence - correct) ** 2))


def risk_at_coverage(confidence: np.ndarray, correct: np.ndarray, coverage: float = AUTO_EXECUTE_COVERAGE) -> float:
    """Share of wrong calls among the `coverage` fraction of calls with the highest confidence."""
    kept = np.argsort(-confidence, kind="mergesort")[: max(1, round(coverage * len(confidence)))]
    return float(1 - correct[kept].mean())


def expected_utility(confidence: np.ndarray, correct: np.ndarray) -> dict[str, float]:
    """Mean utility per call when a call runs only above the break-even confidence of its risk level."""
    utilities = {}
    for level, cost in WRONG_CALL_COSTS.items():
        executed = confidence > cost / (cost - 1)
        utilities[level] = float(np.where(executed, np.where(correct, 1.0, cost), 0.0).mean())
    return utilities


def summarize(confidence, correct) -> dict:
    confidence, correct = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=bool)
    if len(confidence) == 0:
        return {"n": 0}
    return {
        "n": len(confidence),
        "accuracy": float(correct.mean()),
        "auroc": auroc(confidence, correct),
        "ece": ece(confidence, correct),
        "brier": brier(confidence, correct),
        "risk_at_80_coverage": risk_at_coverage(confidence, correct),
        "utility": expected_utility(confidence, correct),
    }


def paired_auroc_difference(first, second, correct, seed: int, resamples: int = 2000) -> dict:
    """AUROC(first) - AUROC(second) on the same calls, with a 95% bootstrap interval over calls."""
    first, second, correct = np.asarray(first, float), np.asarray(second, float), np.asarray(correct, bool)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(resamples):
        draw = rng.integers(0, len(correct), len(correct))
        difference = auroc(first[draw], correct[draw]) - auroc(second[draw], correct[draw])
        if not np.isnan(difference):
            differences.append(difference)
    low, high = np.percentile(differences, [2.5, 97.5])
    return {"difference": auroc(first, correct) - auroc(second, correct), "ci95": [float(low), float(high)]}
