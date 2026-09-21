from __future__ import annotations

from tokencheck.training.models import MetricComparison, PromotionDecision


class PromotionPolicy:
    version = "1"

    def __init__(self, minimum_primary_improvement: float = 0.0, max_protected_regression: float = 0.0) -> None:
        self.minimum_primary_improvement = minimum_primary_improvement
        self.max_protected_regression = max_protected_regression

    def decide(
        self, comparisons: tuple[MetricComparison, ...], primary_metric: str
    ) -> PromotionDecision:
        reasons: list[str] = []
        primary = next((item for item in comparisons if item.metric == primary_metric), None)
        if primary is None:
            reasons.append(f"primary metric missing: {primary_metric}")
        elif primary.delta < self.minimum_primary_improvement:
            reasons.append(f"primary metric improvement below threshold: {primary.delta:.4f}")
        for comparison in comparisons:
            if comparison.protected and comparison.delta < -self.max_protected_regression:
                reasons.append(f"protected metric regressed: {comparison.metric} ({comparison.delta:.4f})")
        return PromotionDecision(
            approved=not reasons,
            reasons=tuple(reasons),
            comparisons=comparisons,
            policy_version=self.version,
        )
