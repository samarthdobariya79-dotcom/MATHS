"""SQLite database initialization and bulk CSV loader for visit log analytics."""

from __future__ import annotations

import argparse
import csv
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMA_PATH = PROJECT_ROOT / "sql" / "schema.sql"
DEFAULT_QUERIES_PATH = PROJECT_ROOT / "sql" / "queries.sql"


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection with foreign key enforcement enabled."""
    db_str = str(db_path)
    if db_str != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_str)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def create_database(
    db_path: str | Path,
    schema_path: str | Path = DEFAULT_SCHEMA_PATH,
    overwrite: bool = False,
) -> Path:
    """Create the SQLite database tables and indexes from schema.sql."""
    db_file = Path(db_path)
    schema_file = Path(schema_path)
    if not schema_file.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_file}")

    if overwrite and str(db_path) != ":memory:" and db_file.exists():
        db_file.unlink()

    schema_sql = schema_file.read_text(encoding="utf-8")
    conn = get_connection(db_path)
    try:
        conn.executescript(schema_sql)
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.commit()
    finally:
        conn.close()
    return db_file


def _parse_header_indices(header: list[str]) -> tuple[int, int, int, int]:
    """Resolve required CSV column indices regardless of column ordering."""
    required = ("visit_id", "user_id", "page", "timestamp")
    index_map = {name.strip(): idx for idx, name in enumerate(header)}
    missing = [col for col in required if col not in index_map]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    return (
        index_map["visit_id"],
        index_map["user_id"],
        index_map["page"],
        index_map["timestamp"],
    )


def bulk_load_csv(
    db_path: str | Path,
    csv_path: str | Path,
    batch_size: int = 50_000,
) -> tuple[int, int]:
    """Bulk-load a visit log CSV into the SQLite ``users`` and ``visits`` tables.

    Uses a two-pass streaming strategy so ``users`` is populated before
    ``visits`` (satisfying foreign key constraints) with bounded memory.

    Returns:
        Tuple of ``(unique_users_loaded, visits_loaded)``.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_file}")

    # Pass 1: Aggregate distinct users and their first/last seen timestamps.
    user_bounds: dict[str, list[str]] = {}
    with csv_file.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV file is empty: {csv_file}") from exc

        i_vid, i_uid, i_page, i_ts = _parse_header_indices(header)
        for row in reader:
            uid = row[i_uid]
            ts = row[i_ts]
            bounds = user_bounds.get(uid)
            if bounds is None:
                user_bounds[uid] = [ts, ts]
            else:
                if ts < bounds[0]:
                    bounds[0] = ts
                if ts > bounds[1]:
                    bounds[1] = ts

    conn = get_connection(db_path)
    try:
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute("PRAGMA cache_size = -64000;")

        conn.execute("BEGIN;")
        user_rows = ((uid, b[0], b[1]) for uid, b in user_bounds.items())
        conn.executemany(
            """
            INSERT INTO users (user_id, first_seen, last_seen)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                first_seen = MIN(COALESCE(users.first_seen, excluded.first_seen), excluded.first_seen),
                last_seen = MAX(COALESCE(users.last_seen, excluded.last_seen), excluded.last_seen);
            """,
            user_rows,
        )

        # Pass 2: Stream visit rows in chunks into the visits table.
        total_visits = 0
        batch: list[tuple[int, str, str, str]] = []
        insert_visit_sql = (
            "INSERT INTO visits (visit_id, user_id, page, timestamp) VALUES (?, ?, ?, ?);"
        )

        with csv_file.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            next(reader)  # skip header
            for row in reader:
                batch.append((int(row[i_vid]), row[i_uid], row[i_page], row[i_ts]))
                if len(batch) >= batch_size:
                    conn.executemany(insert_visit_sql, batch)
                    total_visits += len(batch)
                    batch.clear()

            if batch:
                conn.executemany(insert_visit_sql, batch)
                total_visits += len(batch)
                batch.clear()

        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    return len(user_bounds), total_visits


def populate_exact_counts(db_path: str | Path, dataset_name: str = "visits_100000") -> int:
    """Compute overall and daily distinct user counts from ``visits`` and upsert into ``exact_counts``."""
    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN;")
        overall = conn.execute(
            "SELECT COUNT(DISTINCT user_id), COUNT(*) FROM visits;"
        ).fetchone()
        daily_rows = conn.execute(
            """
            SELECT DATE(timestamp), COUNT(DISTINCT user_id), COUNT(*)
            FROM visits
            GROUP BY DATE(timestamp)
            ORDER BY DATE(timestamp);
            """
        ).fetchall()

        records: list[tuple[str, str, int, int]] = [
            ("overall", dataset_name, int(overall[0]), int(overall[1]))
        ]
        for day, distinct_users, total_events in daily_rows:
            records.append(
                ("day", str(day), int(distinct_users), int(total_events))
            )

        conn.executemany(
            """
            INSERT INTO exact_counts (scope, scope_value, true_unique, total_events)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(scope, scope_value) DO UPDATE SET
                true_unique = excluded.true_unique,
                total_events = excluded.total_events,
                computed_at = datetime('now');
            """,
            records,
        )
        conn.commit()
        return len(records)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Initialize SQLite database from schema.sql and bulk-load a visit log CSV."
    )
    parser.add_argument("--db", type=Path, required=True, help="Target SQLite database path.")
    parser.add_argument(
        "--schema",
        type=Path,
        default=DEFAULT_SCHEMA_PATH,
        help="Path to schema.sql.",
    )
    parser.add_argument("--csv", type=Path, help="Optional CSV file to bulk-load.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing database file before creating schema.",
    )
    parser.add_argument(
        "--record-exact-counts",
        action="store_true",
        help="Also compute and store overall/daily exact counts in exact_counts.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Dataset label for exact_counts (defaults to CSV stem).",
    )
    args = parser.parse_args()

    create_database(args.db, schema_path=args.schema, overwrite=args.overwrite)
    print(f"Initialized database at {args.db}")

    if args.csv is not None:
        n_users, n_visits = bulk_load_csv(args.db, args.csv)
        print(f"Loaded {n_users:,} users and {n_visits:,} visits from {args.csv}")
        if args.record_exact_counts:
            label = args.dataset_name or args.csv.stem
            n_counts = populate_exact_counts(args.db, dataset_name=label)
            print(f"Recorded {n_counts} exact_counts rows for '{label}'")


if __name__ == "__main__":
    main()
