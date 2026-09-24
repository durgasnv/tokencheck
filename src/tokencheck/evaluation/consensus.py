from __future__ import annotations

from statistics import fmean, pstdev

from tokencheck.domain import EvaluatorJudgment, QualityScores, TrainingEligibility


class ConsensusPolicy:
    version = "1"

    def __init__(
        self,
        silver_confidence: float = 0.8,
        max_disagreement: float = 0.2,
    ) -> None:
        self.silver_confidence = silver_confidence
        self.max_disagreement = max_disagreement

    def combine(
        self, judgments: tuple[EvaluatorJudgment, ...]
    ) -> tuple[QualityScores, float, float, float, bool, str | None, TrainingEligibility]:
        active = tuple(judgment for judgment in judgments if not judgment.abstained)
        if not active:
            zero = QualityScores(
                correctness=0, relevance=0, completeness=0,
                instruction_following=0, factual_support=0, style=0,
                appropriate_uncertainty=0,
            )
            return zero, 0.5, 1.0, 0.0, True, "all evaluators abstained", TrainingEligibility.QUARANTINED
        by_family: dict[str, list[EvaluatorJudgment]] = {}
        for judgment in active:
            by_family.setdefault(judgment.evaluator_family, []).append(judgment)
        fields = tuple(QualityScores.model_fields)
        scores = QualityScores(**{
            field: fmean(
                fmean(getattr(judgment.scores, field) for judgment in family)
                for family in by_family.values()
            )
            for field in fields
        })
        probabilities = [
            fmean(judgment.hallucination_probability for judgment in family)
            for family in by_family.values()
        ]
        cross_family_disagreement = (
            pstdev(probabilities) * 2 if len(probabilities) > 1 else 0.0
        )
        within_family_disagreement = max(
            (
                pstdev(item.hallucination_probability for item in family) * 2
                if len(family) > 1 else 0.0
            )
            for family in by_family.values()
        )
        disagreement = min(1.0, max(cross_family_disagreement, within_family_disagreement))
        confidence = fmean(
            fmean(judgment.confidence for judgment in family)
            for family in by_family.values()
        ) * (1 - disagreement)
        abstained = disagreement > self.max_disagreement
        reason = "evaluator disagreement exceeds threshold" if abstained else None
        if abstained:
            eligibility = TrainingEligibility.QUARANTINED
        elif len(by_family) >= 2 and confidence >= self.silver_confidence:
            eligibility = TrainingEligibility.SILVER
        else:
            eligibility = TrainingEligibility.ANALYSIS_ONLY
        return scores, fmean(probabilities), disagreement, confidence, abstained, reason, eligibility
