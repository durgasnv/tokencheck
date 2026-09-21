from __future__ import annotations

import math
import re
from collections import Counter

from tokencheck.domain import EvidenceDocument


_WORD = re.compile(r"[\w'-]+", re.UNICODE)


def terms(text: str) -> tuple[str, ...]:
    return tuple(match.group(0).casefold() for match in _WORD.finditer(text))


class LocalEvidenceIndex:
    def __init__(self, documents: tuple[EvidenceDocument, ...]) -> None:
        ids = [document.evidence_id for document in documents]
        if len(ids) != len(set(ids)):
            raise ValueError("evidence IDs must be unique")
        self.documents = documents
        self._terms = tuple(Counter(terms(document.text)) for document in documents)
        self._document_frequency = Counter(
            token for counts in self._terms for token in counts
        )

    def search(self, query: str, limit: int = 3) -> tuple[tuple[EvidenceDocument, float], ...]:
        if limit <= 0:
            return ()
        query_counts = Counter(terms(query))
        scored: list[tuple[EvidenceDocument, float]] = []
        count = max(1, len(self.documents))
        for document, document_terms in zip(self.documents, self._terms, strict=True):
            score = 0.0
            for token, frequency in query_counts.items():
                if token not in document_terms:
                    continue
                inverse_frequency = math.log((count + 1) / (self._document_frequency[token] + 1)) + 1
                score += min(frequency, document_terms[token]) * inverse_frequency
            if score > 0:
                scored.append((document, score))
        scored.sort(key=lambda item: (-item[1], item[0].evidence_id))
        return tuple(scored[:limit])
