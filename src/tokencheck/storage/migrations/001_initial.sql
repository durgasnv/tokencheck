PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_versions (
    identity_hash TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    revision TEXT NOT NULL,
    manifest_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tokenizer_versions (
    identity_hash TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    revision TEXT NOT NULL,
    chat_template_hash TEXT NOT NULL,
    manifest_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS interactions (
    interaction_id TEXT PRIMARY KEY,
    client_request_id TEXT NOT NULL UNIQUE,
    schema_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    model_identity_hash TEXT NOT NULL REFERENCES model_versions(identity_hash),
    tokenizer_identity_hash TEXT NOT NULL REFERENCES tokenizer_versions(identity_hash),
    prompt_artifact_sha256 TEXT NOT NULL,
    response_artifact_sha256 TEXT NOT NULL,
    code_version TEXT NOT NULL,
    record_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    interaction_id TEXT NOT NULL REFERENCES interactions(interaction_id),
    position INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    name TEXT,
    PRIMARY KEY (interaction_id, position)
);

CREATE TABLE IF NOT EXISTS generations (
    interaction_id TEXT PRIMARY KEY REFERENCES interactions(interaction_id),
    response TEXT NOT NULL,
    finish_reason TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    parameters_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS token_measurements (
    interaction_id TEXT PRIMARY KEY REFERENCES interactions(interaction_id),
    method TEXT NOT NULL,
    user_text_tokens INTEGER NOT NULL,
    system_tokens INTEGER NOT NULL,
    history_tokens INTEGER NOT NULL,
    serialized_input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    special_tokens INTEGER NOT NULL,
    characters_in INTEGER NOT NULL,
    characters_out INTEGER NOT NULL,
    bytes_in INTEGER NOT NULL,
    bytes_out INTEGER NOT NULL,
    context_window INTEGER NOT NULL,
    truncated INTEGER NOT NULL,
    truncation_policy TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS workflow_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    interaction_id TEXT NOT NULL REFERENCES interactions(interaction_id),
    event_type TEXT NOT NULL,
    created_at TEXT NOT NULL,
    details_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_interactions_created_at
ON interactions(created_at);

CREATE INDEX IF NOT EXISTS idx_events_interaction
ON workflow_events(interaction_id, event_id);

CREATE TRIGGER IF NOT EXISTS interactions_no_update
BEFORE UPDATE ON interactions BEGIN
    SELECT RAISE(ABORT, 'interactions are append-only');
END;
CREATE TRIGGER IF NOT EXISTS interactions_no_delete
BEFORE DELETE ON interactions BEGIN
    SELECT RAISE(ABORT, 'interactions are append-only');
END;
CREATE TRIGGER IF NOT EXISTS messages_no_update
BEFORE UPDATE ON messages BEGIN
    SELECT RAISE(ABORT, 'messages are append-only');
END;
CREATE TRIGGER IF NOT EXISTS messages_no_delete
BEFORE DELETE ON messages BEGIN
    SELECT RAISE(ABORT, 'messages are append-only');
END;
CREATE TRIGGER IF NOT EXISTS generations_no_update
BEFORE UPDATE ON generations BEGIN
    SELECT RAISE(ABORT, 'generations are append-only');
END;
CREATE TRIGGER IF NOT EXISTS generations_no_delete
BEFORE DELETE ON generations BEGIN
    SELECT RAISE(ABORT, 'generations are append-only');
END;
CREATE TRIGGER IF NOT EXISTS token_measurements_no_update
BEFORE UPDATE ON token_measurements BEGIN
    SELECT RAISE(ABORT, 'token measurements are append-only');
END;
CREATE TRIGGER IF NOT EXISTS token_measurements_no_delete
BEFORE DELETE ON token_measurements BEGIN
    SELECT RAISE(ABORT, 'token measurements are append-only');
END;
