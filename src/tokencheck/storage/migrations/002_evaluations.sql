CREATE TABLE IF NOT EXISTS evaluations (
    evaluation_id TEXT PRIMARY KEY,
    interaction_id TEXT NOT NULL REFERENCES interactions(interaction_id),
    created_at TEXT NOT NULL,
    hallucination_probability REAL NOT NULL,
    disagreement REAL NOT NULL,
    confidence REAL NOT NULL,
    abstained INTEGER NOT NULL,
    training_eligibility TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    record_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_evaluations_interaction
ON evaluations(interaction_id, created_at);

CREATE TRIGGER IF NOT EXISTS evaluations_no_update
BEFORE UPDATE ON evaluations BEGIN
    SELECT RAISE(ABORT, 'evaluations are append-only');
END;
CREATE TRIGGER IF NOT EXISTS evaluations_no_delete
BEFORE DELETE ON evaluations BEGIN
    SELECT RAISE(ABORT, 'evaluations are append-only');
END;
