from __future__ import annotations

from collections import Counter


def brier_score(probabilities: tuple[float, ...], labels: tuple[int, ...]) -> float:
    if not probabilities or len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must have equal non-zero length")
    return sum((probability - label) ** 2 for probability, label in zip(probabilities, labels, strict=True)) / len(labels)


def expected_calibration_error(
    probabilities: tuple[float, ...], labels: tuple[int, ...], bins: int = 10
) -> float:
    if bins <= 0 or not probabilities or len(probabilities) != len(labels):
        raise ValueError("valid equal-length values and positive bins are required")
    total = len(labels)
    error = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        members = [
            (p, y) for p, y in zip(probabilities, labels, strict=True)
            if low <= p < high or (index == bins - 1 and p == 1)
        ]
        if members:
            confidence = sum(p for p, _ in members) / len(members)
            accuracy = sum(y for _, y in members) / len(members)
            error += len(members) / total * abs(confidence - accuracy)
    return error


def cohens_kappa(first: tuple[str, ...], second: tuple[str, ...]) -> float:
    if not first or len(first) != len(second):
        raise ValueError("annotation sequences must have equal non-zero length")
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / len(first)
    first_counts, second_counts = Counter(first), Counter(second)
    labels = set(first_counts) | set(second_counts)
    expected = sum(first_counts[label] * second_counts[label] for label in labels) / len(first) ** 2
    return 1.0 if expected == 1 and observed == 1 else (observed - expected) / (1 - expected)
