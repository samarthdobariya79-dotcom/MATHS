"""Single-command launcher for Visit Log Analytics (instant mode by default, --full for full rebuild)."""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cms import CountMinSketch
from src.data_gen import generate_logs
from src.hll import HyperLogLog
from src.merge import top_n


def _run_module(args: list[str]) -> None:
    """Run a Python module in PROJECT_ROOT and exit on failure."""
    result = subprocess.run([sys.executable, "-m", *args], cwd=PROJECT_ROOT)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def _ensure_data_and_db() -> None:
    """Generate CSVs and SQLite DB only if they do not already exist."""
    csv_names = ("visits_1000.csv", "visits_10000.csv", "visits_100000.csv")
    missing_csv = any(not (PROJECT_ROOT / "data" / name).exists() for name in csv_names)
    if missing_csv:
        print("Data files missing; generating synthetic Zipf CSVs...")
        _run_module(["src.data_gen"])

    db_path = PROJECT_ROOT / "data" / "visits.db"
    if not db_path.exists():
        print("SQLite database missing; initializing and loading visits_100000.csv...")
        _run_module(
            [
                "src.db",
                "--db",
                "data/visits.db",
                "--csv",
                "data/visits_100000.csv",
                "--overwrite",
                "--record-exact-counts",
            ]
        )


def _print_sqlite_summary() -> None:
    """Query data/visits.db for a live ground-truth summary."""
    db_path = PROJECT_ROOT / "data" / "visits.db"
    conn = sqlite3.connect(str(db_path))
    try:
        total_visits, distinct_users = conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT user_id) FROM visits;"
        ).fetchone()
        exact_rows = conn.execute("SELECT COUNT(*) FROM exact_counts;").fetchone()[0]
        exp_rows = conn.execute("SELECT COUNT(*) FROM experiment_runs;").fetchone()[0]
        top_pages = conn.execute(
            """
            SELECT page, COUNT(DISTINCT user_id) AS u, COUNT(*) AS v
            FROM visits GROUP BY page ORDER BY u DESC LIMIT 3;
            """
        ).fetchall()
        top_users = conn.execute(
            """
            SELECT user_id, COUNT(*) AS cnt
            FROM visits GROUP BY user_id ORDER BY cnt DESC, user_id ASC LIMIT 3;
            """
        ).fetchall()
    finally:
        conn.close()

    print(f"  Database file     : {db_path.name} ({db_path.stat().st_size:,} bytes)")
    print(f"  Visits / Users    : {total_visits:,} visits across {distinct_users:,} unique users")
    print(f"  Stored tables     : {exact_rows} exact_counts rows, {exp_rows:,} experiment_runs rows")
    pages_str = ", ".join(f"{p} ({u:,} users)" for p, u, _ in top_pages)
    users_str = ", ".join(f"{u} ({c:,})" for u, c in top_users)
    print(f"  Top 3 pages       : {pages_str}")
    print(f"  Top 3 heavy users : {users_str}")


def _run_instant_sketch_demo() -> None:
    """Run a fast (~0.5s) live HyperLogLog, Count-Min Sketch, and Merge verification."""
    # 1. HLL scaling check up to 50,000 distinct IDs
    for n in (1_000, 10_000, 50_000):
        hll = HyperLogLog(p=14, seed=0)
        for i in range(n):
            hll.add(f"user_{i}")
        tracemalloc.start()
        s = {f"user_{i}" for i in range(n)}
        set_mem, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        del s
        est = hll.estimate()
        err = abs(est - n) / n * 100
        print(
            f"  HLL (n={n:>6,}, p=14): est={est:>9,.1f} ({err:.2f}% err) | "
            f"HLL={hll.memory_bytes():,} B vs set={set_mem:,} B ({set_mem / hll.memory_bytes():.1f}x smaller)"
        )

    # 2. Live two-server split + merge on 50,000 Zipf events
    rows = generate_logs(n_events=50_000, n_users=5_000, zipf_a=1.3, seed=42)
    stream = [r["user_id"] for r in rows]
    mid = len(stream) // 2

    hll_a = HyperLogLog.from_iterable(stream[:mid], p=14, seed=0)
    hll_b = HyperLogLog.from_iterable(stream[mid:], p=14, seed=0)
    hll_full = HyperLogLog.from_iterable(stream, p=14, seed=0)
    hll_a.merge(hll_b)

    cms_a = CountMinSketch.from_iterable(stream[:mid], epsilon=0.001, delta=0.01, seed=0)
    cms_b = CountMinSketch.from_iterable(stream[mid:], epsilon=0.001, delta=0.01, seed=0)
    cms_full = CountMinSketch.from_iterable(stream, epsilon=0.001, delta=0.01, seed=0)
    cms_a.merge(cms_b)

    exact = Counter(stream)
    cms_top5 = top_n(cms_a, exact.keys(), n=5)
    exact_top5 = exact.most_common(5)
    top5_match = sum(1 for (cu, _), (eu, _) in zip(cms_top5, exact_top5) if cu == eu)

    print(
        f"  Two-server merge  : HLL registers identical={np.array_equal(hll_a.registers, hll_full.registers)}, "
        f"CMS tables identical={np.array_equal(cms_a.table, cms_full.table)}"
    )
    print(
        f"  Merged HLL union  : est={hll_a.estimate():,.1f} vs true={len(exact):,} "
        f"| Top-5 heavy hitters matched={top5_match}/5"
    )


def _print_saved_experiments_summary() -> None:
    """Display summary metrics from reports/experiment_results.json (running experiments if absent)."""
    results_path = PROJECT_ROOT / "reports" / "experiment_results.json"
    if not results_path.exists():
        print("Saved benchmark results missing; running Experiments 1-5...")
        _run_module(["src.experiments"])

    data = json.loads(results_path.read_text(encoding="utf-8"))
    exp1_p14 = next(r for r in data["experiment_1"] if r["p"] == 14)
    exp2_10 = next(r for r in data["experiment_2"] if r["p"] == 14 and r["n_unique"] == 10)
    exp3_1m = next(r for r in data["experiment_3"] if r["n_unique"] == 1_000_000)
    exp4 = data["experiment_4"]
    exp5 = data["experiment_5"]

    print(
        f"  Exp 1 (p=14, 500 trials): Empirical SE={exp1_p14['empirical_se']*100:.4f}% "
        f"vs Theory={exp1_p14['theoretical_se']*100:.4f}%"
    )
    print(
        f"  Exp 2 (Linear Counting) : p=14, n=10 error drops from "
        f"{exp2_10['mae_without_lc']*100:,.2f}% to {exp2_10['mae_with_lc']*100:.2f}%"
    )
    print(
        f"  Exp 3 (1M unique users) : HLL={exp3_1m['hll_bytes']:,} B "
        f"vs Python set={exp3_1m['set_bytes']:,} B (SQLite disk={exp3_1m['sql_bytes']:,} B)"
    )
    print(
        f"  Exp 4 (1,000 trials)    : {exp4['within_1_se']*100:.1f}% / {exp4['within_2_se']*100:.1f}% / "
        f"{exp4['within_3_se']*100:.1f}% within 1/2/3 SE"
    )
    print(
        f"  Exp 5 (Overlap merge)   : Merged HLL={exp5['merged_hll_est']:,.0f} "
        f"({exp5['merged_rel_error']*100:+.2f}%) vs Naive sum={exp5['naive_sum']:,.0f} ({exp5['naive_sum_rel_error']*100:+.2f}%)"
    )
    plots = sorted((PROJECT_ROOT / "reports").glob("*.png"))
    print(f"  Generated plots ({len(plots)})   : " + ", ".join(p.name for p in plots))


def run_instant() -> None:
    """Fast (~3-4s) startup check: SQLite summary, live HLL+CMS demo, saved benchmarks, and pytest."""
    t0 = time.perf_counter()

    print("\n[1/4] SQLite Warehouse & Ground-Truth Summary")
    print("=" * 78)
    _ensure_data_and_db()
    _print_sqlite_summary()

    print("\n[2/4] Live HyperLogLog, Count-Min Sketch & Merge Demo")
    print("=" * 78)
    _run_instant_sketch_demo()

    print("\n[3/4] Benchmark Results & Saved Charts (reports/)")
    print("=" * 78)
    _print_saved_experiments_summary()

    print("\n[4/4] Automated Test Suite (pytest)")
    print("=" * 78, flush=True)
    _run_module(["pytest", "-q"])

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 78)
    print(f"Project ready and verified in {elapsed:.2f}s.")
    print("Tip: run 'npm run full' to regenerate all CSVs, DB, and run all 4,000+ benchmark trials.")
    print("=" * 78)


def run_full() -> None:
    """Full end-to-end rebuild of datasets, SQLite warehouse, demos, benchmarks, and tests."""
    t0 = time.perf_counter()
    steps = [
        ("Generating synthetic Zipf CSV datasets", ["src.data_gen"]),
        (
            "Initializing SQLite warehouse & loading visits_100000.csv",
            [
                "src.db",
                "--db",
                "data/visits.db",
                "--csv",
                "data/visits_100000.csv",
                "--overwrite",
                "--record-exact-counts",
            ],
        ),
        ("Running HyperLogLog accuracy & memory demo", ["src.demo_hll"]),
        ("Running distributed HLL + CMS merge & Top-20 demo", ["src.merge"]),
        ("Generating Count-Min Sketch error-vs-width plot", ["src.cms_width_plot"]),
        ("Running full Experiments 1-5 benchmarks & plots", ["src.experiments"]),
        ("Running automated pytest suite", ["pytest", "-v"]),
    ]
    total = len(steps)
    for idx, (label, mod_args) in enumerate(steps, start=1):
        print(f"\n[{idx}/{total}] {label}")
        print("=" * 78, flush=True)
        _run_module(mod_args)

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 78)
    print(f"Full rebuild and verification completed in {elapsed:.1f}s.")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Visit Log Analytics project.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--instant",
        action="store_true",
        help="Fast (~3-4s) live check, summary, and pytest suite (default).",
    )
    mode.add_argument(
        "--full",
        action="store_true",
        help="Rebuild all CSVs, SQLite DB, and re-run all ~2-minute benchmark trials.",
    )
    args = parser.parse_args()

    if args.full:
        run_full()
    else:
        run_instant()


if __name__ == "__main__":
    main()
