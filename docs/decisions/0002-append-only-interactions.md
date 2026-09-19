# ADR 0002: Append-only interaction ledger

## Status

Accepted.

## Decision

Persisted messages, generations, and token measurements are immutable.
Corrections and later evaluations create new versioned records instead of
overwriting observations. Content-addressed artifact files are immutable.

## Consequences

Experiments remain auditable and replayable. Storage grows over time and needs
an explicit retention policy. Administrative repair, if ever required, must be
performed outside normal application commands and recorded separately.
