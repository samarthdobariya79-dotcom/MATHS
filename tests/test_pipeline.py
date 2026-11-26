"""Verification tests for data generation, SQLite loading, and analytical queries."""

from __future__ import annotations

import csv
import math
import re
import sqlite3
import statistics
import tempfile
import unittest
from collections import Counter
from datetime import datetime
from pathlib import Path

from src.data_gen import DAYS_SPAN, PAGES, generate_ids, generate_logs, save_logs_csv
from src.db import (
    DEFAULT_QUERIES_PATH,
    DEFAULT_SCHEMA_PATH,
    bulk_load_csv,
    create_database,
    get_connection,
    populate_exact_counts,
)

USER_ID_RE = re.compile(r"^user_\d{5,}$")


def _split_sql_statements(sql_text: str) -> list[str]:
    """Split a SQL script into individual statements using sqlite3.complete_statement."""
    statements: list[str] = []
    buffer: list[str] = []
    for line in sql_text.splitlines(keepends=True):
        stripped = line.strip()
        if not buffer and (not stripped or stripped.startswith("--")):
            continue
        buffer.append(line)
        candidate = "".join(buffer)
        if sqlite3.complete_statement(candidate):
            cleaned = candidate.strip()
            if cleaned:
                statements.append(cleaned)
            buffer.clear()
    if buffer and "".join(buffer).strip():
        statements.append("".join(buffer).strip())
    return statements


class VisitLogPipelineTests(unittest.TestCase):
    def test_generate_logs_guarantees_all_users_and_zipf_skew(self) -> None:
        n_events = 10_000
        n_users = 500
        rows = generate_logs(n_events=n_events, n_users=n_users, zipf_a=1.3, seed=42)

        self.assertEqual(len(rows), n_events)
        self.assertEqual(
            list(rows[0].keys()),
            ["visit_id", "user_id", "page", "timestamp"],
        )

        counts = Counter(r["user_id"] for r in rows)
        self.assertEqual(len(counts), n_users)
        self.assertGreaterEqual(min(counts.values()), 1)

        # Verify user_id format and presence of user_00001..user_00500.
        expected_users = {f"user_{i:05d}" for i in range(1, n_users + 1)}
        self.assertEqual(set(counts.keys()), expected_users)
        for uid in expected_users:
            self.assertRegex(uid, USER_ID_RE)

        # Verify Zipf skew: top 5 users should represent far more visits than bottom 5.
        freqs = sorted(counts.values(), reverse=True)
        self.assertGreater(sum(freqs[:5]), sum(freqs[-5:]) * 10)

        # Verify pages and 30-day timestamp span.
        pages_seen = {r["page"] for r in rows}
        self.assertTrue(pages_seen.issubset(set(PAGES)))
        self.assertEqual(len(pages_seen), len(PAGES))

        dates = {datetime.strptime(r["timestamp"], "%Y-%m-%d %H:%M:%S").date() for r in rows}
        self.assertEqual(len(dates), DAYS_SPAN)

        # Verify visit_id sequence 1..n_events and chronological timestamp order.
        self.assertEqual([r["visit_id"] for r in rows], list(range(1, n_events + 1)))
        timestamps = [r["timestamp"] for r in rows]
        self.assertEqual(timestamps, sorted(timestamps))

    def test_generate_logs_edge_case_equal_events_and_users(self) -> None:
        rows = generate_logs(n_events=50, n_users=50, seed=7)
        self.assertEqual(len(rows), 50)
        self.assertEqual(len({r["user_id"] for r in rows}), 50)

        with self.assertRaises(ValueError):
            generate_logs(n_events=10, n_users=11)

    def test_generate_logs_reproducibility(self) -> None:
        a = generate_logs(200, 30, seed=99)
        b = generate_logs(200, 30, seed=99)
        c = generate_logs(200, 30, seed=100)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_generate_ids_format(self) -> None:
        ids = generate_ids(5)
        self.assertEqual(
            ids,
            ["user_000001", "user_000002", "user_000003", "user_000004", "user_000005"],
        )
        self.assertEqual(generate_ids(0), [])
        with self.assertRaises(ValueError):
            generate_ids(-1)

    def test_schema_bulk_load_and_all_five_queries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = tmp_dir / "visits_test.csv"
            db_path = tmp_dir / "test.db"

            n_events = 8_000
            n_users = 400
            save_logs_csv(csv_path, n_events=n_events, n_users=n_users, zipf_a=1.3, seed=42)

            create_database(db_path, schema_path=DEFAULT_SCHEMA_PATH, overwrite=True)
            users_loaded, visits_loaded = bulk_load_csv(db_path, csv_path, batch_size=1_500)
            self.assertEqual(users_loaded, n_users)
            self.assertEqual(visits_loaded, n_events)

            exact_rows = populate_exact_counts(db_path, dataset_name="visits_test")
            self.assertEqual(exact_rows, 31)  # 1 overall + 30 days

            conn = get_connection(db_path)
            try:
                # Verify tables and requested indexes exist.
                tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table';"
                    ).fetchall()
                }
                self.assertTrue(
                    {"users", "visits", "exact_counts", "experiment_runs"}.issubset(tables)
                )

                indexes = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='index';"
                    ).fetchall()
                }
                self.assertIn("idx_visits_user_id", indexes)
                self.assertIn("idx_visits_timestamp", indexes)

                # Verify foreign key enforcement on visits -> users.
                with self.assertRaises(sqlite3.IntegrityError):
                    conn.execute(
                        "INSERT INTO visits (visit_id, user_id, page, timestamp) VALUES (?, ?, ?, ?);",
                        (999_999, "user_missing", "/", "2026-01-01 00:00:00"),
                    )

                # Insert synthetic experiment_runs rows to verify query (d).
                overall_exact_id = conn.execute(
                    "SELECT id FROM exact_counts WHERE scope='overall' AND scope_value='visits_test';"
                ).fetchone()[0]
                exp_rows = [
                    (8, 1, n_users, 412.0, (412.0 - n_users) / n_users, 1, overall_exact_id),
                    (8, 2, n_users, 388.0, (388.0 - n_users) / n_users, 2, overall_exact_id),
                    (8, 3, n_users, 405.0, (405.0 - n_users) / n_users, 3, overall_exact_id),
                    (12, 1, n_users, 402.0, (402.0 - n_users) / n_users, 1, overall_exact_id),
                    (12, 2, n_users, 399.0, (399.0 - n_users) / n_users, 2, overall_exact_id),
                ]
                conn.executemany(
                    """
                    INSERT INTO experiment_runs (p, trial, true_count, estimate, rel_error, seed, exact_count_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    exp_rows,
                )
                conn.commit()

                # Load and execute all 5 queries from sql/queries.sql.
                statements = _split_sql_statements(
                    DEFAULT_QUERIES_PATH.read_text(encoding="utf-8")
                )
                self.assertEqual(len(statements), 5)

                # Query a) overall & daily COUNT(DISTINCT user_id)
                res_a = conn.execute(statements[0]).fetchall()
                self.assertEqual(res_a[0][0], "OVERALL")
                self.assertEqual(res_a[0][1], n_users)
                self.assertEqual(res_a[0][2], n_events)
                self.assertEqual(len(res_a), 31)

                # Query b) top 10 pages by distinct visitors
                res_b = conn.execute(statements[1]).fetchall()
                self.assertEqual(len(res_b), 10)
                distinct_counts_b = [r[1] for r in res_b]
                self.assertEqual(distinct_counts_b, sorted(distinct_counts_b, reverse=True))

                # Query c) exact rolling 7-day unique visitors via CTE + self-join
                res_c = conn.execute(statements[2]).fetchall()
                self.assertEqual(len(res_c), DAYS_SPAN)
                for day_str, rolling_count in res_c:
                    brute_force = conn.execute(
                        """
                        SELECT COUNT(DISTINCT user_id)
                        FROM visits
                        WHERE DATE(timestamp) BETWEEN DATE(?, '-6 days') AND ?;
                        """,
                        (day_str, day_str),
                    ).fetchone()[0]
                    self.assertEqual(
                        rolling_count,
                        brute_force,
                        msg=f"Mismatch on rolling 7d count for {day_str}",
                    )

                # Query d) per-p mean and variance of rel_error (sqrt taken in Python)
                res_d = conn.execute(statements[3]).fetchall()
                self.assertEqual(len(res_d), 2)
                p8_errs = [r[4] for r in exp_rows if r[0] == 8]
                p12_errs = [r[4] for r in exp_rows if r[0] == 12]
                self.assertEqual(res_d[0][0], 8)
                self.assertEqual(res_d[0][1], 3)
                self.assertAlmostEqual(res_d[0][2], statistics.mean(p8_errs), places=10)
                self.assertAlmostEqual(math.sqrt(res_d[0][3]), statistics.pstdev(p8_errs), places=10)
                self.assertAlmostEqual(math.sqrt(res_d[0][4]), statistics.stdev(p8_errs), places=10)
                self.assertEqual(res_d[1][0], 12)
                self.assertEqual(res_d[1][1], 2)
                self.assertAlmostEqual(res_d[1][2], statistics.mean(p12_errs), places=10)
                self.assertAlmostEqual(math.sqrt(res_d[1][3]), statistics.pstdev(p12_errs), places=10)
                self.assertAlmostEqual(math.sqrt(res_d[1][4]), statistics.stdev(p12_errs), places=10)

                # Query e) top 20 most frequent users
                res_e = conn.execute(statements[4]).fetchall()
                self.assertEqual(len(res_e), 20)
                with csv_path.open("r", encoding="utf-8", newline="") as f:
                    reader = csv.DictReader(f)
                    py_counts = Counter(row["user_id"] for row in reader)
                expected_top20 = sorted(
                    py_counts.items(), key=lambda kv: (-kv[1], kv[0])
                )[:20]
                self.assertEqual(res_e, expected_top20)
            finally:
                conn.close()

    def test_rolling_7d_query_handles_gap_days(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gap.db"
            create_database(db_path, schema_path=DEFAULT_SCHEMA_PATH, overwrite=True)
            conn = get_connection(db_path)
            try:
                conn.executemany(
                    "INSERT INTO users (user_id, first_seen, last_seen) VALUES (?, ?, ?);",
                    [
                        ("user_00001", "2026-01-01 08:00:00", "2026-01-04 09:00:00"),
                        ("user_00002", "2026-01-01 10:00:00", "2026-01-01 10:00:00"),
                        ("user_00003", "2026-01-10 12:00:00", "2026-01-10 12:00:00"),
                    ],
                )
                conn.executemany(
                    "INSERT INTO visits (visit_id, user_id, page, timestamp) VALUES (?, ?, ?, ?);",
                    [
                        (1, "user_00001", "/", "2026-01-01 08:00:00"),
                        (2, "user_00002", "/", "2026-01-01 10:00:00"),
                        (3, "user_00001", "/docs", "2026-01-04 09:00:00"),
                        (4, "user_00003", "/pricing", "2026-01-10 12:00:00"),
                    ],
                )
                conn.commit()

                statements = _split_sql_statements(
                    DEFAULT_QUERIES_PATH.read_text(encoding="utf-8")
                )
                res_c = conn.execute(statements[2]).fetchall()
                self.assertEqual(len(res_c), 10)
                for day_str, rolling_count in res_c:
                    brute_force = conn.execute(
                        """
                        SELECT COUNT(DISTINCT user_id)
                        FROM visits
                        WHERE DATE(timestamp) BETWEEN DATE(?, '-6 days') AND ?;
                        """,
                        (day_str, day_str),
                    ).fetchone()[0]
                    self.assertEqual(rolling_count, brute_force, msg=f"Gap mismatch on {day_str}")
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
