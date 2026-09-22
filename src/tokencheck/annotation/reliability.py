from __future__ import annotations

from collections import defaultdict

from tokencheck.annotation.models import AgreementReport, HumanClaimAnnotation
from tokencheck.evaluation.metrics import cohens_kappa


def agreement_report(
    annotations: tuple[HumanClaimAnnotation, ...],
) -> AgreementReport:
    grouped: dict[str, list[HumanClaimAnnotation]] = defaultdict(list)
    for annotation in annotations:
        grouped[annotation.claim_id].append(annotation)
    first: list[str] = []
    second: list[str] = []
    unpaired = 0
    for values in grouped.values():
        by_annotator = {value.annotator_id: value for value in values}
        independent = sorted(by_annotator.values(), key=lambda item: item.annotator_id)
        if len(independent) < 2:
            unpaired += len(independent)
            continue
        first.append(independent[0].label.value)
        second.append(independent[1].label.value)
        unpaired += max(0, len(independent) - 2)
    if not first:
        return AgreementReport(
            paired_claims=0, observed_agreement=0, cohens_kappa=0,
            unpaired_annotations=unpaired,
        )
    observed = sum(left == right for left, right in zip(first, second, strict=True)) / len(first)
    return AgreementReport(
        paired_claims=len(first),
        observed_agreement=observed,
        cohens_kappa=cohens_kappa(tuple(first), tuple(second)),
        unpaired_annotations=unpaired,
    )
