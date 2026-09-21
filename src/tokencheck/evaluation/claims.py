from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ClaimSpan:
    text: str
    start: int
    end: int


_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")


def extract_claims(response: str) -> tuple[ClaimSpan, ...]:
    """Conservative sentence-level baseline for replaceable claim extraction."""
    claims: list[ClaimSpan] = []
    cursor = 0
    for piece in _BOUNDARY.split(response):
        text = piece.strip()
        if not text:
            cursor += len(piece)
            continue
        start = response.find(text, cursor)
        end = start + len(text)
        cursor = end
        claims.append(ClaimSpan(text=text, start=start, end=end))
    return tuple(claims)
