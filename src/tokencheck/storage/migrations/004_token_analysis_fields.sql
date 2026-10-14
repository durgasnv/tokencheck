ALTER TABLE token_measurements
ADD COLUMN context_tokens INTEGER NOT NULL DEFAULT 0;

ALTER TABLE token_measurements
ADD COLUMN tokens_per_second REAL NOT NULL DEFAULT 0;
