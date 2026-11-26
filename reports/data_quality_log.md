# Data Quality Verification Log

**Datasets Checked:** `data/visits_1000.csv`, `data/visits_10000.csv`, `data/visits_100000.csv`  
**Primary SQLite Warehouse:** `data/visits.db` (tables: `users`, `visits`, `exact_counts`, `experiment_runs`)  
**Verification Date (Local):** `2026-11-26`  
**Generator Seed / Zipf:** `seed = 42`, `zipf_a = 1.3`  
**Total Rows Checked:** `3,000,000` CSV rows across 3 datasets (`1,000,000` rows loaded into `visits.db`)

---

## Quality Check Checklist & Remediation Log

| Check Category | What to Check | Verification Rule / Query | Outcome (`PASS`/`FAIL`) | Count Affected | What Was Done (Action / Remediation) |
| --- | --- | --- | --- | --- | --- |
| **Missing Values** | Null, empty, or whitespace-only values in `visit_id`, `user_id`, `page`, or `timestamp`. | CSV row scan for empty fields across all 3 files; SQL check `WHERE user_id IS NULL OR TRIM(user_id) = '' OR page IS NULL OR timestamp IS NULL` | `PASS` | `0` | Verified 0 missing or blank fields across all 3,000,000 CSV rows and 1,000,000 DB rows; enforced `NOT NULL` constraints in `sql/schema.sql`. |
| **Duplicates** | Duplicate primary keys (`visit_id`) across CSV and SQLite `visits`. | Unique `visit_id` set check in CSVs; SQL `SELECT visit_id, COUNT(*) FROM visits GROUP BY visit_id HAVING COUNT(*) > 1;` | `PASS` | `0` | Verified `visit_id` runs strictly `1..1,000,000` with 0 duplicates; enforced `INTEGER PRIMARY KEY` on `visits(visit_id)`. |
| **Wrong Formats** | `user_id` pattern (`^user_\d{5,}$`), ISO `timestamp` (`YYYY-MM-DD HH:MM:SS` inside `2026-01-01`..`2026-01-30`), valid `page` from allowlist of 20 paths. | Regex `^user_\d{5,}$`, `datetime.strptime` bounds check, and `PAGES` set membership check across all 3 CSVs | `PASS` | `0` | Verified 0 malformed `user_id`, 0 invalid/out-of-range timestamps, and 0 unknown pages across all 3,000,000 rows. |
| **Users With No Visits** | Orphan user rows in `users` that have zero matching records in `visits`. | `SELECT COUNT(*) FROM users u LEFT JOIN visits v ON u.user_id = v.user_id WHERE v.visit_id IS NULL;` | `PASS` | `0` | Confirmed all `100,000` rows in `users` have `>= 1` visit (`src/db.py` builds `users` directly from CSV pass 1). |
| **Cardinality & Skew Invariant** | Exact distinct `user_id` count equals `n_users` (`1,000`, `10,000`, `100,000`), every user appears `>= 1` time, and Zipf skew holds. | `assert distinct_count == n_users` in `src/data_gen.py`; SQL `exact_counts` (`31` rows: `1` overall = `100,000` + `30` daily rows `6,213..6,418`) | `PASS` | `0` | Enforced assertion at generation time and persisted exact overall & daily counts in `exact_counts`. |
| **Referential Integrity** | Every `visits.user_id` references an existing `users.user_id` with `PRAGMA foreign_keys = ON`. | `PRAGMA foreign_key_check(visits);` | `PASS` | `0` | Loaded deduplicated `users` before chunked `visits` inside one atomic transaction in `src/db.py`; verified 0 FK violations. |

---

## Incident / Action Notes

- **Run Summary:** Automated Python and SQLite audit across `visits_1000.csv` (46,855,179 B, 1,000 distinct users), `visits_10000.csv` (46,855,138 B, 10,000 distinct users), `visits_100000.csv` (46,855,272 B, 100,000 distinct users), and `data/visits.db` (141,438,976 B, 100,000 users, 1,000,000 visits, 31 `exact_counts` rows, 3,000 `experiment_runs` rows). All 6 quality categories passed with `0` affected anomalies.
- **Anomalies Observed:** None (`0` missing values, `0` duplicate `visit_id` keys, `0` format errors, `0` users without visits, `0` foreign-key errors).
- **Follow-up Actions:** Added `generate_ids(n_unique)` and explicit distinct-user assertions in `src/data_gen.py`; aligned `exact_counts` (`scope`, `scope_value`, `true_unique`) with Project 3 schema specification.
