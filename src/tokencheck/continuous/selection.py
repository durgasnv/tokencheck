from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime, timedelta

from tokencheck.continuous.models import SelectionCandidate


class AuditSelectionPolicy:
    """Delayed, bounded selection biased toward uncertainty, disagreement, and risk."""

    def __init__(
        self,
        minimum_age: timedelta = timedelta(hours=24),
        max_per_source: int = 20,
        max_per_generator: int = 50,
    ) -> None:
        if minimum_age.total_seconds() < 0 or max_per_source <= 0 or max_per_generator <= 0:
            raise ValueError("selection limits and delay must be valid")
        self.minimum_age = minimum_age
        self.max_per_source = max_per_source
        self.max_per_generator = max_per_generator

    def select(
        self,
        candidates: tuple[SelectionCandidate, ...],
        limit: int,
        now: datetime | None = None,
    ) -> tuple[SelectionCandidate, ...]:
        if limit <= 0:
            raise ValueError("selection limit must be positive")
        current = now or datetime.now(UTC)
        eligible = [
            candidate for candidate in candidates
            if current - candidate.created_at >= self.minimum_age
        ]
        eligible.sort(key=lambda item: (-self._priority(item), item.record_id))
        source_counts: Counter[str] = Counter()
        generator_counts: Counter[str] = Counter()
        selected: list[SelectionCandidate] = []
        for candidate in eligible:
            if source_counts[candidate.source] >= self.max_per_source:
                continue
            if generator_counts[candidate.generator] >= self.max_per_generator:
                continue
            selected.append(candidate)
            source_counts[candidate.source] += 1
            generator_counts[candidate.generator] += 1
            if len(selected) == limit:
                break
        return tuple(selected)

    @staticmethod
    def _priority(candidate: SelectionCandidate) -> float:
        uncertainty = 1 - candidate.evaluator_confidence
        boundary = 1 - abs(candidate.hallucination_probability - 0.5) * 2
        return (
            0.3 * candidate.risk
            + 0.25 * candidate.evaluator_disagreement
            + 0.2 * uncertainty
            + 0.15 * candidate.novelty
            + 0.1 * boundary
        )
