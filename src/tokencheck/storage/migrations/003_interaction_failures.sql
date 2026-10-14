CREATE TABLE IF NOT EXISTS interaction_failures (
    failure_id TEXT PRIMARY KEY,
    client_request_id TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    stage TEXT NOT NULL,
    model_identity_hash TEXT NOT NULL REFERENCES model_versions(identity_hash),
    error_type TEXT NOT NULL,
    error_message TEXT NOT NULL,
    code_version TEXT NOT NULL,
    record_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_interaction_failures_created_at
ON interaction_failures(created_at, failure_id);

CREATE TRIGGER IF NOT EXISTS interaction_failures_no_update
BEFORE UPDATE ON interaction_failures BEGIN
    SELECT RAISE(ABORT, 'interaction failures are append-only');
END;

CREATE TRIGGER IF NOT EXISTS interaction_failures_no_delete
BEFORE DELETE ON interaction_failures BEGIN
    SELECT RAISE(ABORT, 'interaction failures are append-only');
END;
