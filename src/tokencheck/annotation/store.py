from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from tokencheck.annotation.models import AdjudicatedClaim, HumanClaimAnnotation


class AnnotationStore:
    """Append-only local annotations; annotator IDs should be pseudonymous."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.annotations = self.root / "annotations"
        self.adjudications = self.root / "adjudications"
        self.annotations.mkdir(parents=True, exist_ok=True)
        self.adjudications.mkdir(parents=True, exist_ok=True)

    def add_annotation(self, annotation: HumanClaimAnnotation) -> HumanClaimAnnotation:
        duplicate = tuple(self.annotations.glob(
            f"{self._safe(annotation.claim_id)}-*-{self._safe(annotation.annotator_id)}.json"
        ))
        if duplicate:
            raise ValueError("annotator already labeled this claim")
        target = self.annotations / (
            f"{self._safe(annotation.claim_id)}-{annotation.annotation_id}-"
            f"{self._safe(annotation.annotator_id)}.json"
        )
        self._atomic_write(target, annotation.model_dump_json(indent=2).encode() + b"\n")
        return annotation

    def add_adjudication(self, adjudication: AdjudicatedClaim) -> AdjudicatedClaim:
        sources = {annotation.annotation_id: annotation for annotation in self.list_annotations()}
        selected = [sources.get(identifier) for identifier in adjudication.source_annotation_ids]
        if any(item is None for item in selected):
            raise ValueError("adjudication references unknown source annotation")
        claims = {item.claim_id for item in selected if item is not None}
        annotators = {item.annotator_id for item in selected if item is not None}
        if claims != {adjudication.claim_id} or len(annotators) < 2:
            raise ValueError("adjudication requires two independent labels for the same claim")
        target = self.adjudications / f"{self._safe(adjudication.claim_id)}.json"
        if target.exists():
            raise ValueError("claim is already adjudicated")
        self._atomic_write(target, adjudication.model_dump_json(indent=2).encode() + b"\n")
        return adjudication

    def list_annotations(self) -> tuple[HumanClaimAnnotation, ...]:
        return tuple(
            HumanClaimAnnotation.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted(self.annotations.glob("*.json"))
        )

    def list_adjudications(self) -> tuple[AdjudicatedClaim, ...]:
        return tuple(
            AdjudicatedClaim.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted(self.adjudications.glob("*.json"))
        )

    @staticmethod
    def _safe(value: str) -> str:
        if not value.strip() or any(character in value for character in "/\\"):
            raise ValueError("annotation identifiers must be path-safe")
        return value

    @staticmethod
    def _atomic_write(target: Path, payload: bytes) -> None:
        with NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_path = Path(temporary.name)
        try:
            os.replace(temporary_path, target)
        finally:
            temporary_path.unlink(missing_ok=True)
