from __future__ import annotations

import re

from tokencheck.domain import ClaimAssessment, ClaimLabel, EvidenceDocument
from tokencheck.evaluation.claims import ClaimSpan
from tokencheck.evaluation.retrieval import LocalEvidenceIndex, terms


_NEGATIONS = {"no", "not", "never", "none", "without", "cannot", "can't", "isn't", "wasn't"}
_NON_FACTUAL = re.compile(r"^(i think|i feel|please|perhaps|maybe|in my opinion)\b", re.I)


class LexicalEntailmentDetector:
    name = "lexical-entailment"
    version = "1"

    def assess(
        self, claim: ClaimSpan, evidence_index: LocalEvidenceIndex
    ) -> ClaimAssessment:
        if _NON_FACTUAL.search(claim.text):
            return self._result(claim, ClaimLabel.NON_FACTUAL, (), "non-factual cue")
        matches = evidence_index.search(claim.text)
        if not matches:
            return self._result(
                claim, ClaimLabel.NOT_ENOUGH_INFORMATION, (), "no relevant local evidence"
            )
        document, _ = matches[0]
        claim_terms = set(terms(claim.text))
        evidence_terms = set(terms(document.text))
        content_terms = claim_terms - {"a", "an", "the", "is", "are", "was", "were"}
        overlap = len(content_terms & evidence_terms) / max(1, len(content_terms))
        claim_negated = bool(claim_terms & _NEGATIONS)
        evidence_negated = bool(evidence_terms & _NEGATIONS)
        if overlap >= 0.65 and claim_negated != evidence_negated:
            label = ClaimLabel.CONTRADICTED
            reason = "high lexical overlap with opposite negation polarity"
        elif overlap >= 0.65:
            label = ClaimLabel.SUPPORTED
            reason = "high lexical coverage in local evidence"
        else:
            label = ClaimLabel.NOT_ENOUGH_INFORMATION
            reason = "retrieved evidence has insufficient lexical coverage"
        return self._result(claim, label, (document,), reason, overlap)

    def _result(
        self,
        claim: ClaimSpan,
        label: ClaimLabel,
        documents: tuple[EvidenceDocument, ...],
        explanation: str,
        strength: float = 1.0,
    ) -> ClaimAssessment:
        labels = tuple(ClaimLabel)
        base = 0.1 / (len(labels) - 1)
        probability = min(0.9, max(0.55, 0.55 + 0.35 * strength))
        probabilities = {item: base for item in labels}
        probabilities[label] = probability
        remainder = (1 - probability) / (len(labels) - 1)
        probabilities = {item: probability if item == label else remainder for item in labels}
        return ClaimAssessment(
            text=claim.text,
            response_start=claim.start,
            response_end=claim.end,
            label=label,
            probabilities=probabilities,
            evidence_ids=tuple(document.evidence_id for document in documents),
            detector_name=self.name,
            detector_version=self.version,
            explanation=explanation,
        )
