-- SQLite schema for visit log analytics and cardinality estimation experiments.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    first_seen TEXT,
    last_seen TEXT
);

CREATE TABLE IF NOT EXISTS visits (
    visit_id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL,
    page TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(user_id)
        ON DELETE CASCADE
        ON UPDATE CASCADE
);

CREATE TABLE IF NOT EXISTS exact_counts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL,
    scope_value TEXT NOT NULL,
    true_unique INTEGER NOT NULL CHECK (true_unique >= 0),
    total_events INTEGER NOT NULL DEFAULT 0 CHECK (total_events >= 0),
    computed_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (scope, scope_value)
);

CREATE TABLE IF NOT EXISTS experiment_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    p INTEGER NOT NULL CHECK (p > 0),
    trial INTEGER NOT NULL CHECK (trial >= 0),
    true_count INTEGER NOT NULL CHECK (true_count >= 0),
    estimate REAL NOT NULL CHECK (estimate >= 0.0),
    rel_error REAL NOT NULL,
    seed INTEGER NOT NULL,
    exact_count_id INTEGER DEFAULT NULL,
    FOREIGN KEY (exact_count_id) REFERENCES exact_counts(id)
        ON DELETE SET NULL
        ON UPDATE CASCADE
);

-- Requested indexes on visits(user_id) and visits(timestamp).
CREATE INDEX IF NOT EXISTS idx_visits_user_id ON visits(user_id);
CREATE INDEX IF NOT EXISTS idx_visits_timestamp ON visits(timestamp);

-- Covering index to accelerate per-page distinct visitor counts.
CREATE INDEX IF NOT EXISTS idx_visits_page_user ON visits(page, user_id);

-- Indexes supporting experiment analysis and foreign-key lookups.
CREATE INDEX IF NOT EXISTS idx_experiment_runs_p ON experiment_runs(p);
CREATE INDEX IF NOT EXISTS idx_experiment_runs_exact_count_id ON experiment_runs(exact_count_id);
