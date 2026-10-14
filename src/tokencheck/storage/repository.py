from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Iterator

from tokencheck.domain import (
    EvaluationRecord,
    FailedInteractionRecord,
    InteractionRecord,
)
from tokencheck.hashing import canonical_json, sha256_json


class InteractionRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path.resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        migration_root = files("tokencheck.storage.migrations")
        migration_names = sorted(
            item.name for item in migration_root.iterdir() if item.name.endswith(".sql")
        )
        with self.connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(version TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            applied = {
                row[0] for row in connection.execute("SELECT version FROM schema_migrations")
            }
            for name in migration_names:
                if name in applied:
                    continue
                sql = migration_root.joinpath(name).read_text(encoding="utf-8")
                connection.executescript(sql)
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                    (name, datetime.now(UTC).isoformat()),
                )
            connection.commit()

    def save(self, record: InteractionRecord) -> InteractionRecord:
        model_json = canonical_json(record.model.model_dump(mode="json"))
        tokenizer_json = canonical_json(record.tokens.tokenizer.model_dump(mode="json"))
        model_hash = sha256_json(record.model.model_dump(mode="json"))
        tokenizer_hash = sha256_json(record.tokens.tokenizer.model_dump(mode="json"))
        record_json = record.model_dump_json()

        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "INSERT OR IGNORE INTO model_versions "
                "(identity_hash, name, revision, manifest_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    model_hash,
                    record.model.name,
                    record.model.revision,
                    model_json,
                    record.created_at.isoformat(),
                ),
            )
            connection.execute(
                "INSERT OR IGNORE INTO tokenizer_versions "
                "(identity_hash, name, revision, chat_template_hash, manifest_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    tokenizer_hash,
                    record.tokens.tokenizer.name,
                    record.tokens.tokenizer.revision,
                    record.tokens.tokenizer.chat_template_hash,
                    tokenizer_json,
                    record.created_at.isoformat(),
                ),
            )
            connection.execute(
                "INSERT INTO interactions "
                "(interaction_id, client_request_id, schema_version, created_at, status, "
                "model_identity_hash, tokenizer_identity_hash, prompt_artifact_sha256, "
                "response_artifact_sha256, code_version, record_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(record.interaction_id),
                    record.client_request_id,
                    record.schema_version,
                    record.created_at.isoformat(),
                    record.status.value,
                    model_hash,
                    tokenizer_hash,
                    record.prompt_artifact_sha256,
                    record.response_artifact_sha256,
                    record.code_version,
                    record_json,
                ),
            )
            connection.executemany(
                "INSERT INTO messages "
                "(interaction_id, position, role, content, name) VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        str(record.interaction_id),
                        position,
                        message.role,
                        message.content,
                        message.name,
                    )
                    for position, message in enumerate(record.messages)
                ],
            )
            connection.execute(
                "INSERT INTO generations "
                "(interaction_id, response, finish_reason, latency_ms, parameters_json, metadata_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    str(record.interaction_id),
                    record.generation.response,
                    record.generation.finish_reason,
                    record.generation.latency_ms,
                    canonical_json(record.parameters.model_dump(mode="json")),
                    canonical_json(record.generation.metadata),
                ),
            )
            tokens = record.tokens
            connection.execute(
                "INSERT INTO token_measurements "
                "(interaction_id, method, user_text_tokens, system_tokens, "
                "history_tokens, serialized_input_tokens, output_tokens, total_tokens, "
                "special_tokens, characters_in, characters_out, bytes_in, bytes_out, "
                "context_window, truncated, truncation_policy, context_tokens, "
                "tokens_per_second) VALUES "
                "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(record.interaction_id),
                    tokens.method,
                    tokens.user_text_tokens,
                    tokens.system_tokens,
                    tokens.history_tokens,
                    tokens.serialized_input_tokens,
                    tokens.output_tokens,
                    tokens.total_tokens,
                    tokens.special_tokens,
                    tokens.characters_in,
                    tokens.characters_out,
                    tokens.bytes_in,
                    tokens.bytes_out,
                    tokens.context_window,
                    int(tokens.truncated),
                    tokens.truncation_policy,
                    tokens.context_tokens,
                    tokens.tokens_per_second,
                ),
            )
            connection.execute(
                "INSERT INTO workflow_events "
                "(interaction_id, event_type, created_at, details_json) VALUES (?, ?, ?, ?)",
                (
                    str(record.interaction_id),
                    "generated",
                    record.created_at.isoformat(),
                    canonical_json({"status": record.status.value}),
                ),
            )
            connection.commit()
        return record

    def get_by_request_id(self, client_request_id: str) -> InteractionRecord | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM interactions WHERE client_request_id = ?",
                (client_request_id,),
            ).fetchone()
        return InteractionRecord.model_validate_json(row[0]) if row else None

    def get(self, interaction_id: str) -> InteractionRecord | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM interactions WHERE interaction_id = ?",
                (interaction_id,),
            ).fetchone()
        return InteractionRecord.model_validate_json(row[0]) if row else None

    def list_records(self, model_name: str | None = None) -> tuple[InteractionRecord, ...]:
        with self.connect() as connection:
            if model_name is None:
                rows = connection.execute(
                    "SELECT record_json FROM interactions ORDER BY created_at, interaction_id"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT i.record_json FROM interactions AS i "
                    "JOIN model_versions AS m ON m.identity_hash = i.model_identity_hash "
                    "WHERE m.name = ? ORDER BY i.created_at, i.interaction_id",
                    (model_name,),
                ).fetchall()
        return tuple(InteractionRecord.model_validate_json(row[0]) for row in rows)

    def raw_count(self) -> int:
        with self.connect() as connection:
            row = connection.execute("SELECT COUNT(*) FROM interactions").fetchone()
        return int(row[0])

    def save_failure(self, record: FailedInteractionRecord) -> FailedInteractionRecord:
        model_json = canonical_json(record.model.model_dump(mode="json"))
        model_hash = sha256_json(record.model.model_dump(mode="json"))
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "INSERT OR IGNORE INTO model_versions "
                "(identity_hash, name, revision, manifest_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    model_hash,
                    record.model.name,
                    record.model.revision,
                    model_json,
                    record.created_at.isoformat(),
                ),
            )
            connection.execute(
                "INSERT INTO interaction_failures "
                "(failure_id, client_request_id, created_at, stage, model_identity_hash, "
                "error_type, error_message, code_version, record_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(record.failure_id),
                    record.client_request_id,
                    record.created_at.isoformat(),
                    record.stage.value,
                    model_hash,
                    record.error_type,
                    record.error_message,
                    record.code_version,
                    record.model_dump_json(),
                ),
            )
            connection.commit()
        return record

    def get_failure_by_request_id(
        self, client_request_id: str
    ) -> FailedInteractionRecord | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM interaction_failures WHERE client_request_id = ?",
                (client_request_id,),
            ).fetchone()
        return FailedInteractionRecord.model_validate_json(row[0]) if row else None

    def list_failures(self) -> tuple[FailedInteractionRecord, ...]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT record_json FROM interaction_failures "
                "ORDER BY created_at, failure_id"
            ).fetchall()
        return tuple(FailedInteractionRecord.model_validate_json(row[0]) for row in rows)

    def raw_failure_count(self) -> int:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM interaction_failures"
            ).fetchone()
        return int(row[0])

    def save_evaluation(self, record: EvaluationRecord) -> EvaluationRecord:
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO evaluations "
                "(evaluation_id, interaction_id, created_at, hallucination_probability, "
                "disagreement, confidence, abstained, training_eligibility, policy_version, record_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(record.evaluation_id), str(record.interaction_id),
                    record.created_at.isoformat(), record.hallucination_probability,
                    record.disagreement, record.confidence, int(record.abstained),
                    record.training_eligibility.value, record.policy_version,
                    record.model_dump_json(),
                ),
            )
            connection.commit()
        return record

    def list_evaluations(self) -> tuple[EvaluationRecord, ...]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT record_json FROM evaluations ORDER BY created_at, evaluation_id"
            ).fetchall()
        return tuple(EvaluationRecord.model_validate_json(row[0]) for row in rows)
