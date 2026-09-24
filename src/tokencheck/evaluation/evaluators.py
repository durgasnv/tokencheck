from __future__ import annotations

from typing import Protocol

from tokencheck.domain import (
    ClaimAssessment,
    ClaimLabel,
    EvaluatorJudgment,
    EvidenceDocument,
    InteractionRecord,
    QualityScores,
)


class Evaluator(Protocol):
    def evaluate(
        self,
        interaction: InteractionRecord,
        claims: tuple[ClaimAssessment, ...],
        evidence: tuple[EvidenceDocument, ...],
    ) -> EvaluatorJudgment: ...


class EvidenceCoverageEvaluator:
    """Transparent baseline judge; not a substitute for calibrated quality labels."""

    name = "evidence-coverage"
    version = "1"
    rubric_version = "1"

    def evaluate(
        self,
        interaction: InteractionRecord,
        claims: tuple[ClaimAssessment, ...],
        evidence: tuple[EvidenceDocument, ...],
    ) -> EvaluatorJudgment:
        factual = tuple(c for c in claims if c.label != ClaimLabel.NON_FACTUAL)
        supported = sum(c.label == ClaimLabel.SUPPORTED for c in factual)
        contradicted = sum(c.label == ClaimLabel.CONTRADICTED for c in factual)
        unknown = sum(c.label == ClaimLabel.NOT_ENOUGH_INFORMATION for c in factual)
        if not factual:
            support = 4.0
            hallucination = 0.0
            confidence = 0.55
        else:
            support = 4 * supported / len(factual)
            hallucination = (contradicted + 0.5 * unknown) / len(factual)
            confidence = min(0.9, 0.55 + 0.1 * len(factual))
        response = interaction.generation.response.strip()
        relevance = 0.0 if not response else 3.0
        scores = QualityScores(
            correctness=support,
            relevance=relevance,
            completeness=min(4.0, relevance),
            instruction_following=relevance,
            factual_support=support,
            style=3.0 if response else 0.0,
            appropriate_uncertainty=2.0 if unknown else 3.0,
        )
        return EvaluatorJudgment(
            evaluator_name=self.name,
            evaluator_family="deterministic-lexical",
            evaluator_version=self.version,
            rubric_version=self.rubric_version,
            scores=scores,
            hallucination_probability=hallucination,
            confidence=confidence,
            feedback=(
                f"Supported claims: {supported}; contradicted: {contradicted}; "
                f"insufficient evidence: {unknown}."
            ),
            evidence_ids=tuple(sorted({item for claim in claims for item in claim.evidence_ids})),
        )
