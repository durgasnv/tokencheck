from __future__ import annotations

from tokencheck.domain import EvaluationRecord, EvidenceDocument, InteractionRecord
from tokencheck.evaluation.claims import extract_claims
from tokencheck.evaluation.consensus import ConsensusPolicy
from tokencheck.evaluation.detectors import LexicalEntailmentDetector
from tokencheck.evaluation.evaluators import Evaluator, EvidenceCoverageEvaluator
from tokencheck.evaluation.retrieval import LocalEvidenceIndex


class EvaluationPipeline:
    def __init__(
        self,
        evaluators: tuple[Evaluator, ...] | None = None,
        detector: LexicalEntailmentDetector | None = None,
        consensus: ConsensusPolicy | None = None,
    ) -> None:
        self.evaluators = evaluators or (EvidenceCoverageEvaluator(),)
        self.detector = detector or LexicalEntailmentDetector()
        self.consensus = consensus or ConsensusPolicy()

    def evaluate(
        self, interaction: InteractionRecord, evidence: tuple[EvidenceDocument, ...]
    ) -> EvaluationRecord:
        index = LocalEvidenceIndex(evidence)
        claims = tuple(
            self.detector.assess(claim, index)
            for claim in extract_claims(interaction.generation.response)
        )
        judgments = tuple(
            evaluator.evaluate(interaction, claims, evidence) for evaluator in self.evaluators
        )
        scores, probability, disagreement, confidence, abstained, reason, eligibility = (
            self.consensus.combine(judgments)
        )
        return EvaluationRecord(
            interaction_id=interaction.interaction_id,
            claims=claims,
            judgments=judgments,
            consensus_scores=scores,
            hallucination_probability=probability,
            disagreement=disagreement,
            confidence=confidence,
            abstained=abstained,
            abstention_reason=reason,
            training_eligibility=eligibility,
            policy_version=self.consensus.version,
        )
