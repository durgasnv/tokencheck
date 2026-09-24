from __future__ import annotations

import re

from tokencheck.datasets.models import DatasetRecord
from tokencheck.domain import TrainingEligibility
from tokencheck.hashing import sha256_text


_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")
_COPULA = re.compile(r"\b(is|are|was|were|can|will|has|have)\b", re.I)


def generate_corruptions(record: DatasetRecord) -> tuple[DatasetRecord, ...]:
    """Generate deterministic errors that remain explicitly provenance-marked."""
    variants: list[tuple[str, str]] = []
    number_match = _NUMBER.search(record.response)
    if number_match:
        original = number_match.group(0)
        replacement = (
            str(float(original) + 1).rstrip("0").rstrip(".")
            if "." in original else str(int(original) + 1)
        )
        variants.append((
            "quantity_swap",
            record.response[: number_match.start()] + replacement + record.response[number_match.end() :],
        ))
    copula = _COPULA.search(record.response)
    if copula and not re.search(r"\bnot\b", record.response, re.I):
        variants.append((
            "negation_insertion",
            record.response[: copula.end()] + " not" + record.response[copula.end() :],
        ))
    return tuple(
        record.model_copy(update={
            "record_id": sha256_text(f"{record.record_id}:{kind}:{text}"),
            "source_record_id": f"{record.source_record_id}:synthetic:{kind}",
            "response": text,
            "training_eligibility": TrainingEligibility.REJECTED,
            "qualification_id": None,
            "qualification_source": None,
            "synthetic": True,
            "corruption_type": kind,
            "parent_record_id": record.record_id,
        })
        for kind, text in variants
    )
