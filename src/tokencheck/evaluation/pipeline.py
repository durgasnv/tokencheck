from __future__ import annotations

from tokencheck.artifacts import ArtifactStore
from tokencheck.domain import EvaluationRecord, EvidenceDocument, InteractionRecord
from tokencheck.evaluation.claims import extract_claims
from tokencheck.evaluation.consensus import ConsensusPolicy
from tokencheck.evaluation.detectors import LexicalEntailmentDetector
from tokencheck.evaluation.evaluators import Evaluator, EvidenceCoverageEvaluator
from tokencheck.evaluation.retrieval import LocalEvidenceIndex
from tokencheck.hashing import canonical_json


class EvaluationPipeline:
    def __init__(
        self,
        artifacts: ArtifactStore,
        evaluators: tuple[Evaluator, ...] | None = None,
        detector: LexicalEntailmentDetector | None = None,
        consensus: ConsensusPolicy | None = None,
    ) -> None:
        self.artifacts = artifacts
        self.evaluators = evaluators or (EvidenceCoverageEvaluator(),)
        self.detector = detector or LexicalEntailmentDetector()
        self.consensus = consensus or ConsensusPolicy()

    def evaluate(
        self, interaction: InteractionRecord, evidence: tuple[EvidenceDocument, ...]
    ) -> EvaluationRecord:
        evidence_payload = canonical_json(
            [document.model_dump(mode="json") for document in evidence]
        )
        evidence_artifact_sha256 = self.artifacts.put_text(evidence_payload)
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
            evidence_artifact_sha256=evidence_artifact_sha256,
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
