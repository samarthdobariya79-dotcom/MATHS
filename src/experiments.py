"""Theory-vs-experiment benchmarks for HyperLogLog (Experiments 1 through 5)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sqlite3
import tempfile
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

try:
    from src.data_gen import generate_ids
    from src.db import bulk_load_csv, create_database, get_connection, populate_exact_counts
    from src.hll import HyperLogLog, hash_items
except ImportError:
    from data_gen import generate_ids
    from db import bulk_load_csv, create_database, get_connection, populate_exact_counts
    from hll import HyperLogLog, hash_items

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV_PATH = PROJECT_ROOT / "data" / "visits_100000.csv"
DB_PATH = PROJECT_ROOT / "data" / "visits.db"
SCHEMA_PATH = PROJECT_ROOT / "sql" / "schema.sql"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Fixed reproducible seeds across all experiments
DATA_SEED = 42
EXP1_P_VALUES = (4, 6, 8, 10, 12, 14)
EXP1_TRIALS = 500
EXP1_SEED_BASE = 10_000

EXP2_N_VALUES = (10, 50, 100, 500, 1_000, 5_000, 10_000, 100_000, 1_000_000)
EXP2_TRIALS = 100
EXP2_TRIALS_1M = 30
EXP2_SEED_BASE = 20_000

EXP3_N_VALUES = (10_000, 100_000, 1_000_000)
EXP3_SEED = 0
EXP3_REPEATS = 3

EXP4_P = 14
EXP4_TRIALS = 1_000
EXP4_SEED_BASE = 100_000

EXP5_SEED = 0

_WORKER_USERS: list[str] = []


def _init_worker(users: list[str]) -> None:
    """Store the shared user ID list once per worker process."""
    global _WORKER_USERS
    _WORKER_USERS = users


def _run_exp1_trial_all_p(task: tuple[int, int]) -> list[tuple[int, int, int, float, float, int]]:
    """Hash unique users once per seed, then build HLL for all p values via add_hashes."""
    trial, seed = task
    true_count = len(_WORKER_USERS)
    hashes = hash_items(_WORKER_USERS, seed=seed)

    batch_rows: list[tuple[int, int, int, float, float, int]] = []
    for p in EXP1_P_VALUES:
        hll = HyperLogLog(p=p, seed=seed)
        hll.add_hashes(hashes)
        est = hll.estimate()
        rel_error = (est - true_count) / true_count
        batch_rows.append((p, trial, true_count, est, rel_error, seed))
    return batch_rows


def _run_exp2_seed_batch(task: tuple[int, int, tuple[int, ...]]) -> list[tuple[int, int, int, float, float]]:
    """Hash generated IDs once for a seed, then evaluate p=10 and p=14 across prefix sizes n."""
    seed, max_n, n_subset = task
    ids = _WORKER_USERS[:max_n]
    hashes = hash_items(ids, seed=seed)

    results: list[tuple[int, int, int, float, float]] = []
    for n_unique in n_subset:
        h_slice = hashes[:n_unique]
        for p in (10, 14):
            hll = HyperLogLog(p=p, seed=seed)
            hll.add_hashes(h_slice)
            est_lc = hll.estimate(small_range_correction=True)
            est_raw = hll.estimate(small_range_correction=False)
            results.append(
                (
                    p,
                    n_unique,
                    seed,
                    abs(est_lc - n_unique) / n_unique,
                    abs(est_raw - n_unique) / n_unique,
                )
            )
    return results


def _run_exp4_trial(task: tuple[int, int]) -> tuple[int, float, float, int]:
    """Run one p=14 trial using hash_items + add_hashes for Experiment 4."""
    trial, seed = task
    true_count = len(_WORKER_USERS)
    hashes = hash_items(_WORKER_USERS, seed=seed)
    hll = HyperLogLog(p=EXP4_P, seed=seed)
    hll.add_hashes(hashes)
    est = hll.estimate()
    rel_error = (est - true_count) / true_count
    return (trial, est, rel_error, seed)


def load_unique_users_and_stream(csv_path: Path = DATA_CSV_PATH) -> tuple[list[str], list[str]]:
    """Load all 1,000,000 visit user_ids and sorted 100,000 unique user_ids from CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Expected dataset {csv_path}. Run 'python -m src.data_gen' first."
        )
    stream: list[str] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            stream.append(row["user_id"])
    unique_users = sorted(set(stream))
    return unique_users, stream


def ensure_database(db_path: Path = DB_PATH, csv_path: Path = DATA_CSV_PATH) -> int:
    """Ensure SQLite database matches the current schema with visits_100000 and return its exact_count_id."""
    need_load = not db_path.exists()
    if not need_load:
        conn = get_connection(db_path)
        try:
            row = conn.execute(
                "SELECT id FROM exact_counts WHERE scope = 'overall' AND scope_value = 'visits_100000';"
            ).fetchone()
            if row is None:
                need_load = True
            else:
                return int(row[0])
        except sqlite3.Error:
            need_load = True
        finally:
            conn.close()

    create_database(db_path, schema_path=SCHEMA_PATH, overwrite=True)
    bulk_load_csv(db_path, csv_path)
    populate_exact_counts(db_path, dataset_name="visits_100000")

    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT id FROM exact_counts WHERE scope = 'overall' AND scope_value = 'visits_100000';"
        ).fetchone()
        assert row is not None
        return int(row[0])
    finally:
        conn.close()


def _save_experiment_runs(
    db_path: Path,
    rows: list[tuple[int, int, int, float, float, int, int]],
) -> None:
    """Replace experiment_runs rows with fresh Experiment 1 results."""
    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN;")
        conn.execute("DELETE FROM experiment_runs;")
        conn.executemany(
            """
            INSERT INTO experiment_runs (p, trial, true_count, estimate, rel_error, seed, exact_count_id)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            rows,
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def run_experiment_1(
    unique_users: list[str],
    stream: list[str],
    db_path: Path = DB_PATH,
    exact_count_id: int | None = None,
    max_workers: int | None = None,
) -> list[dict[str, Any]]:
    """Experiment 1: Standard error verification across p in [4, 6, 8, 10, 12, 14] x 500 trials."""
    # Verify mathematically and empirically that HLL is duplicate-invariant and add_hashes matches add.
    check_seed = EXP1_SEED_BASE
    hll_unique = HyperLogLog.from_iterable(unique_users, p=14, seed=check_seed)
    hll_stream = HyperLogLog.from_iterable(stream, p=14, seed=check_seed)
    hll_vec = HyperLogLog(p=14, seed=check_seed)
    hll_vec.add_hashes(hash_items(unique_users, seed=check_seed))
    assert np.array_equal(hll_unique.registers, hll_stream.registers)
    assert np.array_equal(hll_unique.registers, hll_vec.registers)

    tasks = [(trial, EXP1_SEED_BASE + trial) for trial in range(EXP1_TRIALS)]
    workers = max_workers or min(10, os.cpu_count() or 4)

    results_raw: list[tuple[int, int, int, float, float, int]] = []
    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(unique_users,),
        ) as pool:
            for batch in pool.map(_run_exp1_trial_all_p, tasks, chunksize=10):
                results_raw.extend(batch)
    else:
        _init_worker(unique_users)
        for task in tasks:
            results_raw.extend(_run_exp1_trial_all_p(task))

    if exact_count_id is not None:
        db_rows = [
            (p, trial, true_cnt, est, rel_err, seed, exact_count_id)
            for (p, trial, true_cnt, est, rel_err, seed) in results_raw
        ]
        _save_experiment_runs(db_path, db_rows)

    df_runs = pd.DataFrame(
        results_raw,
        columns=["p", "trial", "true_count", "estimate", "rel_error", "seed"],
    )

    summary: list[dict[str, Any]] = []
    for p in EXP1_P_VALUES:
        errs = df_runs.loc[df_runs["p"] == p, "rel_error"].to_numpy(dtype=np.float64)
        n_trials = len(errs)
        df = n_trials - 1
        m = 1 << p
        theory_se = 1.04 / math.sqrt(m)
        empirical_se = float(np.std(errs, ddof=1))
        mean_bias = float(np.mean(errs))

        # Exact 95% chi-square confidence interval for the population standard deviation.
        chi2_upper = float(stats.chi2.ppf(0.975, df))
        chi2_lower = float(stats.chi2.ppf(0.025, df))
        ci_low = empirical_se * math.sqrt(df / chi2_upper)
        ci_high = empirical_se * math.sqrt(df / chi2_lower)

        summary.append(
            {
                "p": p,
                "m": m,
                "trials": n_trials,
                "theoretical_se": theory_se,
                "empirical_se": empirical_se,
                "difference": empirical_se - theory_se,
                "mean_bias": mean_bias,
                "ci_95_low": ci_low,
                "ci_95_high": ci_high,
                "theory_in_95_ci": bool(ci_low <= theory_se <= ci_high),
            }
        )

    df_summary = pd.DataFrame(summary)

    # Plot Experiment 1
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    m_vals = df_summary["m"].to_numpy()
    theory_vals = df_summary["theoretical_se"].to_numpy() * 100.0
    emp_vals = df_summary["empirical_se"].to_numpy() * 100.0
    yerr_low = emp_vals - df_summary["ci_95_low"].to_numpy() * 100.0
    yerr_high = df_summary["ci_95_high"].to_numpy() * 100.0 - emp_vals

    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=150)
    ax.plot(
        m_vals,
        theory_vals,
        marker="s",
        linestyle="--",
        linewidth=2.2,
        color="#d95f02",
        label=r"Theoretical SE ($1.04 / \sqrt{m}$)",
    )
    ax.errorbar(
        m_vals,
        emp_vals,
        yerr=[yerr_low, yerr_high],
        marker="o",
        linestyle="-",
        linewidth=2.3,
        capsize=4,
        color="#1b9e77",
        label=f"Empirical SE ({EXP1_TRIALS} trials/p, 95% $\\chi^2$ CI)",
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(m_vals)
    ax.set_xticklabels([f"{m:,}\n(p={p})" for m, p in zip(m_vals, EXP1_P_VALUES)], fontsize=8.5)

    for m, th, em in zip(m_vals, theory_vals, emp_vals):
        em_offset = 10 if em >= th else -15
        th_offset = -15 if em >= th else 10
        ax.annotate(
            f"{em:.2f}%",
            xy=(m, em),
            xytext=(0, em_offset),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#1b9e77",
        )
        ax.annotate(
            f"{th:.2f}%",
            xy=(m, th),
            xytext=(0, th_offset),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#d95f02",
        )

    ax.set_ylim(0.5, 45)
    ax.set_title(
        "HyperLogLog: Empirical vs. Theoretical Standard Error (100,000 Unique Users)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Number of Registers m = 2^p (log scale)", fontsize=10.5)
    ax.set_ylabel("Relative Standard Error (%, log scale)", fontsize=10.5)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)

    fig.text(
        0.5,
        0.02,
        "Interpretation: Empirical SE with 95% chi-square confidence intervals closely matches 1.04/sqrt(m) across p=4..14.",
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#333333",
    )
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(REPORTS_DIR / "hll_theory_vs_experiment.png", dpi=150)
    plt.close(fig)

    print("\nEXPERIMENT 1 (MAIN): Standard Error Verification (100,000 true unique users, 500 trials/p)")
    print("=" * 112)
    print(
        f"{'p':>3} | {'m':>7} | {'Theory SE':>11} | {'Empirical SE':>12} | "
        f"{'Diff (Emp-Th)':>14} | {'Mean Error (Bias)':>17} | {'95% Chi2 CI':>21} | {'In CI?':>6}"
    )
    print("-" * 112)
    for row in summary:
        ci_str = f"[{row['ci_95_low'] * 100:.2f}%, {row['ci_95_high'] * 100:.2f}%]"
        print(
            f"{row['p']:>3} | {row['m']:>7,} | {row['theoretical_se'] * 100:>10.4f}% | "
            f"{row['empirical_se'] * 100:>11.4f}% | {row['difference'] * 100:>+13.4f}% | "
            f"{row['mean_bias'] * 100:>+16.4f}% | {ci_str:>21} | {str(row['theory_in_95_ci']):>6}"
        )
    print("=" * 112)
    return summary


def run_experiment_2(max_workers: int | None = None) -> list[dict[str, Any]]:
    """Experiment 2: Mean absolute relative error vs n_unique for p=10 and p=14 (with vs without LC)."""
    ids_1m = generate_ids(1_000_000)
    small_ns = tuple(n for n in EXP2_N_VALUES if n < 1_000_000)
    all_ns = EXP2_N_VALUES

    tasks: list[tuple[int, int, tuple[int, ...]]] = []
    for t in range(EXP2_TRIALS):
        seed = EXP2_SEED_BASE + t
        if t < EXP2_TRIALS_1M:
            tasks.append((seed, 1_000_000, all_ns))
        else:
            tasks.append((seed, 100_000, small_ns))

    workers = max_workers or min(10, os.cpu_count() or 4)
    raw: list[tuple[int, int, int, float, float]] = []
    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(ids_1m,),
        ) as pool:
            for batch in pool.map(_run_exp2_seed_batch, tasks, chunksize=4):
                raw.extend(batch)
    else:
        _init_worker(ids_1m)
        for task in tasks:
            raw.extend(_run_exp2_seed_batch(task))

    df = pd.DataFrame(
        raw,
        columns=["p", "n_unique", "seed", "err_with_lc", "err_without_lc"],
    )
    grouped = (
        df.groupby(["p", "n_unique"], as_index=False)
        .agg(
            trials=("seed", "count"),
            mae_with_lc=("err_with_lc", "mean"),
            mae_without_lc=("err_without_lc", "mean"),
        )
        .sort_values(["p", "n_unique"])
    )

    rows: list[dict[str, Any]] = []
    for rec in grouped.to_dict(orient="records"):
        p = int(rec["p"])
        rows.append(
            {
                "p": p,
                "m": 1 << p,
                "n_unique": int(rec["n_unique"]),
                "trials": int(rec["trials"]),
                "mae_with_lc": float(rec["mae_with_lc"]),
                "mae_without_lc": float(rec["mae_without_lc"]),
            }
        )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), dpi=150, sharey=True)
    for ax, p in zip(axes, (10, 14)):
        m = 1 << p
        threshold = 2.5 * m
        sub = [r for r in rows if r["p"] == p]
        ns = [r["n_unique"] for r in sub]
        with_lc = [r["mae_with_lc"] * 100.0 for r in sub]
        without_lc = [r["mae_without_lc"] * 100.0 for r in sub]

        ax.loglog(
            ns,
            without_lc,
            marker="s",
            linestyle="--",
            linewidth=2.0,
            color="#d95f02",
            label="Without linear counting (raw HLL)",
        )
        ax.loglog(
            ns,
            with_lc,
            marker="o",
            linestyle="-",
            linewidth=2.2,
            color="#1b9e77",
            label="With linear counting (small-range fix)",
        )
        ax.axvline(
            threshold,
            color="#7570b3",
            linestyle=":",
            linewidth=1.6,
            label=f"Threshold 2.5m = {int(threshold):,}",
        )
        ax.axhline(
            (1.04 / math.sqrt(m)) * 100.0,
            color="#666666",
            linestyle="-.",
            linewidth=1.2,
            label=f"Theory SE = {104.0 / math.sqrt(m):.2f}%",
        )
        ax.set_title(f"p = {p} (m = {m:,} registers)", fontsize=11, fontweight="bold")
        ax.set_xlabel("True Distinct Count n (log scale)", fontsize=9.5)
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    axes[0].set_ylabel("Mean Absolute Relative Error (%, log scale)", fontsize=10)
    fig.suptitle(
        f"HyperLogLog Error vs. Cardinality n ({EXP2_TRIALS} trials/point; {EXP2_TRIALS_1M} at 1M): Linear Counting Fix",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.02,
        "Interpretation: Without linear counting, empty registers cause huge small-n overestimation until n crosses 2.5m.",
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#333333",
    )
    plt.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(REPORTS_DIR / "hll_error_vs_n.png", dpi=150)
    plt.close(fig)

    print(
        f"\nEXPERIMENT 2: Error vs. n (mean abs relative error: {EXP2_TRIALS} trials/point; {EXP2_TRIALS_1M} at n=1,000,000)"
    )
    print("=" * 88)
    print(f"{'p':>3} | {'n_unique':>10} | {'Trials':>6} | {'With LC (MARE)':>16} | {'Without LC (MARE)':>18}")
    print("-" * 88)
    for r in rows:
        print(
            f"{r['p']:>3} | {r['n_unique']:>10,} | {r['trials']:>6} | "
            f"{r['mae_with_lc'] * 100:>15.2f}% | {r['mae_without_lc'] * 100:>17.2f}%"
        )
    print("=" * 88)
    return rows


def run_experiment_3() -> list[dict[str, Any]]:
    """Experiment 3: Memory (tracemalloc/nbytes/SQLite disk) and best-of-3 speed comparison."""
    rows: list[dict[str, Any]] = []

    for n_unique in EXP3_N_VALUES:
        items = generate_ids(n_unique)

        # 1. Python set: measure memory with tracemalloc (fresh strings + set container)
        tracemalloc.start()
        traced_set = {f"user_{i:06d}" for i in range(1, n_unique + 1)}
        py_mem, _py_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        del traced_set

        set_times: list[float] = []
        for _ in range(EXP3_REPEATS):
            t0 = time.perf_counter()
            py_set = set(items)
            py_count = len(py_set)
            set_times.append(time.perf_counter() - t0)
            assert py_count == n_unique
            del py_set
        py_time = min(set_times)

        # 2. SQLite COUNT(DISTINCT): DB file size is disk storage, not working RAM
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "bench.db"
            conn = sqlite3.connect(str(db_file))
            conn.execute("PRAGMA journal_mode = OFF;")
            conn.execute("PRAGMA synchronous = OFF;")
            conn.execute("CREATE TABLE events (user_id TEXT NOT NULL);")
            t_load0 = time.perf_counter()
            conn.executemany("INSERT INTO events (user_id) VALUES (?);", ((x,) for x in items))
            conn.commit()
            sql_load_time = time.perf_counter() - t_load0

            sql_q_times: list[float] = []
            for _ in range(EXP3_REPEATS):
                t_q0 = time.perf_counter()
                sql_count = int(conn.execute("SELECT COUNT(DISTINCT user_id) FROM events;").fetchone()[0])
                sql_q_times.append(time.perf_counter() - t_q0)
                assert sql_count == n_unique
            sql_query_time = min(sql_q_times)
            conn.close()
            sql_mem = int(db_file.stat().st_size)

        # 3. HLL (p=14): best of 3 runs + registers.nbytes
        hll_times: list[float] = []
        hll_est = 0.0
        hll_mem = 0
        for _ in range(EXP3_REPEATS):
            t0 = time.perf_counter()
            hll = HyperLogLog.from_iterable(items, p=14, seed=EXP3_SEED)
            hll_est = hll.estimate()
            hll_times.append(time.perf_counter() - t0)
            hll_mem = hll.memory_bytes()
        hll_time = min(hll_times)

        rows.append(
            {
                "n_unique": n_unique,
                "set_bytes": py_mem,
                "set_time_s": py_time,
                "sql_bytes": sql_mem,
                "sql_query_time_s": sql_query_time,
                "sql_total_time_s": sql_load_time + sql_query_time,
                "hll_bytes": hll_mem,
                "hll_time_s": hll_time,
                "hll_estimate": hll_est,
            }
        )

    # Bar chart
    labels = [f"{r['n_unique']:,}" for r in rows]
    x = np.arange(len(labels))
    width = 0.25

    fig, (ax_mem, ax_time) = plt.subplots(1, 2, figsize=(11.5, 5.1), dpi=150)

    b1 = ax_mem.bar(x - width, [r["set_bytes"] for r in rows], width, label="Python set (tracemalloc RAM)", color="#386cb0")
    b2 = ax_mem.bar(x, [r["sql_bytes"] for r in rows], width, label="SQLite DB file (disk storage, not RAM)", color="#fdc086")
    b3 = ax_mem.bar(x + width, [r["hll_bytes"] for r in rows], width, label="HLL p=14 (registers.nbytes RAM)", color="#1b9e77")
    ax_mem.set_yscale("log")
    ax_mem.set_xticks(x)
    ax_mem.set_xticklabels(labels)
    ax_mem.set_xlabel("Distinct Users n", fontsize=10)
    ax_mem.set_ylabel("Footprint (bytes, log scale)", fontsize=10)
    ax_mem.set_title("Memory / Disk Storage Comparison", fontsize=11, fontweight="bold")
    ax_mem.grid(True, axis="y", which="both", linestyle="--", alpha=0.35)
    ax_mem.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax_mem.set_ylim(5_000, 3e8)
    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            lbl = f"{val / (1024**2):.1f}M" if val >= 1024**2 else f"{val / 1024:.0f}K"
            ax_mem.annotate(
                lbl,
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    t1 = ax_time.bar(x - width, [r["set_time_s"] for r in rows], width, label="Python set (best of 3)", color="#386cb0")
    t2 = ax_time.bar(x, [r["sql_query_time_s"] for r in rows], width, label="SQLite COUNT(DISTINCT) (best of 3)", color="#fdc086")
    t3 = ax_time.bar(x + width, [r["hll_time_s"] for r in rows], width, label="HLL p=14 (best of 3)", color="#1b9e77")
    ax_time.set_yscale("log")
    ax_time.set_xticks(x)
    ax_time.set_xticklabels(labels)
    ax_time.set_xlabel("Distinct Users n", fontsize=10)
    ax_time.set_ylabel("Best Execution Time (seconds, log scale)", fontsize=10)
    ax_time.set_title("Execution Time Comparison (Best of 3 Runs)", fontsize=11, fontweight="bold")
    ax_time.grid(True, axis="y", which="both", linestyle="--", alpha=0.35)
    ax_time.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax_time.set_ylim(5e-5, 15.0)
    for bars in (t1, t2, t3):
        for bar in bars:
            val = bar.get_height()
            if val < 0.001:
                lbl = f"{val * 1000:.2f}ms"
            elif val < 0.1:
                lbl = f"{val:.3f}s"
            else:
                lbl = f"{val:.2f}s"
            ax_time.annotate(
                lbl,
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    fig.suptitle(
        "Memory/Storage and Runtime: Python set vs. SQLite COUNT(DISTINCT) vs. HyperLogLog (p=14)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.02,
        "Interpretation: HLL stays fixed at 16 KiB RAM (>5,000x smaller than Python set at 1M), trading pure-Python BLAKE2b CPU time for O(1) memory.",
        ha="center",
        fontsize=8.2,
        style="italic",
        color="#333333",
    )
    plt.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(REPORTS_DIR / "memory_and_speed.png", dpi=150)
    plt.close(fig)

    print("\nEXPERIMENT 3: Memory & Best-of-3 Speed (Python set via tracemalloc vs SQLite disk size vs HLL p=14)")
    print("=" * 106)
    print(
        f"{'n_unique':>10} | {'Set RAM (B)':>13} | {'Set Time':>9} | {'SQL Disk (B)':>12} | "
        f"{'SQL Query':>10} | {'SQL Total':>10} | {'HLL RAM (B)':>11} | {'HLL Time':>9}"
    )
    print("-" * 106)
    for r in rows:
        print(
            f"{r['n_unique']:>10,} | {r['set_bytes']:>13,} | {r['set_time_s']:>8.4f}s | "
            f"{r['sql_bytes']:>12,} | {r['sql_query_time_s']:>9.4f}s | {r['sql_total_time_s']:>9.4f}s | "
            f"{r['hll_bytes']:>11,} | {r['hll_time_s']:>8.4f}s"
        )
    print("=" * 106)
    print("Note: SQLite footprint is database file size on disk (storage, not working RAM).")
    return rows


def run_experiment_4(
    unique_users: list[str],
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Experiment 4: Confidence check over 1,000 trials at p=14 vs scipy.stats.norm 68/95/99.7% rule."""
    tasks = [(trial, EXP4_SEED_BASE + trial) for trial in range(EXP4_TRIALS)]
    workers = max_workers or min(10, os.cpu_count() or 4)

    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(unique_users,),
        ) as pool:
            raw = list(pool.map(_run_exp4_trial, tasks, chunksize=20))
    else:
        _init_worker(unique_users)
        raw = [_run_exp4_trial(t) for t in tasks]

    rel_errors = np.array([r[2] for r in raw], dtype=np.float64)
    m = 1 << EXP4_P
    se_theory = 1.04 / math.sqrt(m)
    abs_errs = np.abs(rel_errors)

    within_1 = float(np.mean(abs_errs <= 1.0 * se_theory))
    within_2 = float(np.mean(abs_errs <= 2.0 * se_theory))
    within_3 = float(np.mean(abs_errs <= 3.0 * se_theory))

    norm_1 = float(stats.norm.cdf(1.0) - stats.norm.cdf(-1.0))
    norm_2 = float(stats.norm.cdf(2.0) - stats.norm.cdf(-2.0))
    norm_3 = float(stats.norm.cdf(3.0) - stats.norm.cdf(-3.0))

    # Plot histogram with scipy.stats.norm PDF overlay
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=150)
    ax.hist(
        rel_errors * 100.0,
        bins=32,
        density=True,
        alpha=0.65,
        color="#1b9e77",
        edgecolor="white",
        label=f"Observed errors ({EXP4_TRIALS:,} trials)",
    )
    sigma_pct = se_theory * 100.0
    xs = np.linspace(-3.6 * sigma_pct, 3.6 * sigma_pct, 300)
    pdf = stats.norm.pdf(xs, loc=0.0, scale=sigma_pct)
    ax.plot(xs, pdf, color="#d95f02", linewidth=2.2, label=r"Normal $\mathcal{N}(0, \mathrm{SE}^2)$ (scipy.stats.norm)")

    for k, color in ((1, "#386cb0"), (2, "#7570b3"), (3, "#e7298a")):
        ax.axvline(k * sigma_pct, color=color, linestyle="--", linewidth=1.3, label=f"±{k} SE (±{k*sigma_pct:.2f}%)")
        ax.axvline(-k * sigma_pct, color=color, linestyle="--", linewidth=1.3)

    ax.set_title(
        f"HyperLogLog Relative Error Distribution (p={EXP4_P}, m={m:,}, {EXP4_TRIALS:,} Trials, n=100,000)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Relative Error (%)", fontsize=10.5)
    ax.set_ylabel("Probability Density", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.text(
        0.5,
        0.02,
        f"Interpretation: {within_1*100:.1f}% / {within_2*100:.1f}% / {within_3*100:.1f}% of trials fall within 1 / 2 / 3 SE, matching scipy.stats.norm ({norm_1*100:.1f}% / {norm_2*100:.1f}% / {norm_3*100:.1f}%).",
        ha="center",
        fontsize=8.3,
        style="italic",
        color="#333333",
    )
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(REPORTS_DIR / "hll_confidence_check.png", dpi=150)
    plt.close(fig)

    summary = {
        "p": EXP4_P,
        "m": m,
        "trials": EXP4_TRIALS,
        "true_count": len(unique_users),
        "theoretical_se": se_theory,
        "empirical_se": float(np.std(rel_errors, ddof=1)),
        "mean_bias": float(np.mean(rel_errors)),
        "within_1_se": within_1,
        "within_2_se": within_2,
        "within_3_se": within_3,
        "normal_1_se": norm_1,
        "normal_2_se": norm_2,
        "normal_3_se": norm_3,
    }

    print(f"\nEXPERIMENT 4: Confidence Check (p={EXP4_P}, {EXP4_TRIALS:,} trials, SE_theory={se_theory*100:.4f}%)")
    print("=" * 72)
    print(f"{'Band':>8} | {'Bound':>12} | {'Observed %':>12} | {'Normal (scipy.stats.norm)':>26}")
    print("-" * 72)
    print(f"{'±1 SE':>8} | ±{1*se_theory*100:>9.4f}% | {within_1*100:>11.2f}% | {norm_1*100:>25.2f}%")
    print(f"{'±2 SE':>8} | ±{2*se_theory*100:>9.4f}% | {within_2*100:>11.2f}% | {norm_2*100:>25.2f}%")
    print(f"{'±3 SE':>8} | ±{3*se_theory*100:>9.4f}% | {within_3*100:>11.2f}% | {norm_3*100:>25.2f}%")
    print("=" * 72)
    return summary


def run_experiment_5(stream: list[str]) -> dict[str, Any]:
    """Experiment 5: Merge test on two overlapping streams."""
    mid = len(stream) // 2
    stream_a = stream[:mid]
    stream_b = stream[mid:]

    set_a = set(stream_a)
    set_b = set(stream_b)
    overlap = len(set_a & set_b)
    true_union = len(set_a | set_b)

    hll_a = HyperLogLog.from_iterable(stream_a, p=14, seed=EXP5_SEED)
    hll_b = HyperLogLog.from_iterable(stream_b, p=14, seed=EXP5_SEED)
    hll_full = HyperLogLog.from_iterable(stream, p=14, seed=EXP5_SEED)

    est_a = hll_a.estimate()
    est_b = hll_b.estimate()
    naive_sum = est_a + est_b

    hll_merged = HyperLogLog(p=14, seed=EXP5_SEED)
    hll_merged.registers[:] = hll_a.registers
    hll_merged.merge(hll_b)
    est_merged = hll_merged.estimate()
    est_full = hll_full.estimate()
    registers_identical = bool(np.array_equal(hll_merged.registers, hll_full.registers))

    # Plot bar chart
    categories = [
        f"Server A\n(true {len(set_a):,})",
        f"Server B\n(true {len(set_b):,})",
        "Naive Sum\n(Est A + Est B)",
        "HLL Union\n(Merged)",
        "True Union\n(|A U B|)",
    ]
    values = [est_a, est_b, naive_sum, est_merged, float(true_union)]
    colors = ["#8da0cb", "#8da0cb", "#d95f02", "#1b9e77", "#333333"]

    fig, ax = plt.subplots(figsize=(9.0, 5.1), dpi=150)
    bars = ax.bar(categories, values, color=colors, width=0.58)
    ax.axhline(true_union, color="#333333", linestyle="--", linewidth=1.2, alpha=0.65)
    for bar, val in zip(bars, values):
        ax.annotate(
            f"{val:,.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_ylim(0, max(values) * 1.15)
    ax.set_title(
        f"HyperLogLog Union Merge Test on Two Overlapping Streams (Overlap = {overlap:,} Users)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylabel("Unique User Count", fontsize=10.5)
    ax.set_xlabel("Estimator / Stream Slice", fontsize=10.5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    rel_err_union = (est_merged - true_union) / true_union
    rel_err_sum = (naive_sum - true_union) / true_union
    fig.text(
        0.5,
        0.02,
        f"Interpretation: Merged HLL estimates {est_merged:,.0f} ({rel_err_union*100:+.2f}% error), eliminating the {overlap:,}-user double-count ({rel_err_sum*100:+.1f}% error) of naive addition.",
        ha="center",
        fontsize=8.3,
        style="italic",
        color="#333333",
    )
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(REPORTS_DIR / "hll_merge_overlap.png", dpi=150)
    plt.close(fig)

    summary = {
        "events_a": len(stream_a),
        "events_b": len(stream_b),
        "true_a": len(set_a),
        "true_b": len(set_b),
        "true_overlap": overlap,
        "true_union": true_union,
        "est_a": est_a,
        "est_b": est_b,
        "naive_sum": naive_sum,
        "merged_hll_est": est_merged,
        "full_hll_est": est_full,
        "registers_identical": registers_identical,
        "merged_rel_error": rel_err_union,
        "naive_sum_rel_error": rel_err_sum,
    }

    print("\nEXPERIMENT 5: Merge Test (Overlapping Halves of 1,000,000-Event Visit Stream)")
    print("=" * 72)
    print(f"  Server A true / HLL est   : {len(set_a):,} / {est_a:,.2f}")
    print(f"  Server B true / HLL est   : {len(set_b):,} / {est_b:,.2f}")
    print(f"  True overlap |A & B|      : {overlap:,}")
    print(f"  True union   |A | B|      : {true_union:,}")
    print(f"  Naive sum (Est A + Est B) : {naive_sum:,.2f}  ({rel_err_sum*100:+.2f}% error)")
    print(f"  Merged HLL estimate       : {est_merged:,.2f}  ({rel_err_union*100:+.2f}% error)")
    print(f"  Full-stream HLL estimate  : {est_full:,.2f}  (registers identical: {registers_identical})")
    print("=" * 72)
    return summary


def verify_sql_query_d(db_path: Path) -> list[dict[str, Any]]:
    """Run SQL query (d) for mean & variance via AVG(x*x)-AVG(x)^2 and take sqrt in Python."""
    conn = get_connection(db_path)
    try:
        sql = """
        SELECT
            p,
            COUNT(*) AS n_trials,
            AVG(rel_error) AS mean_rel_error,
            CASE
                WHEN COUNT(*) > 1 THEN
                    MAX(0.0, AVG(rel_error * rel_error) - AVG(rel_error) * AVG(rel_error))
                    * (CAST(COUNT(*) AS REAL) / (COUNT(*) - 1.0))
                ELSE 0.0
            END AS var_rel_error_sample
        FROM experiment_runs
        GROUP BY p
        ORDER BY p ASC;
        """
        df = pd.read_sql_query(sql, conn)
        df["std_rel_error_sample"] = df["var_rel_error_sample"].map(math.sqrt)
        return [
            {
                "p": int(r["p"]),
                "n_trials": int(r["n_trials"]),
                "mean_rel_error": float(r["mean_rel_error"]),
                "var_rel_error_sample": float(r["var_rel_error_sample"]),
                "std_rel_error_sample": float(r["std_rel_error_sample"]),
            }
            for r in df.to_dict(orient="records")
        ]
    finally:
        conn.close()


def run_all_experiments(
    csv_path: Path = DATA_CSV_PATH,
    db_path: Path = DB_PATH,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Run Experiments 1-5 end-to-end and persist SQLite runs, plots, and JSON summary."""
    t_start = time.perf_counter()
    unique_users, stream = load_unique_users_and_stream(csv_path)
    exact_count_id = ensure_database(db_path, csv_path)

    exp1 = run_experiment_1(
        unique_users=unique_users,
        stream=stream,
        db_path=db_path,
        exact_count_id=exact_count_id,
        max_workers=max_workers,
    )
    sql_verify = verify_sql_query_d(db_path)
    exp2 = run_experiment_2(max_workers=max_workers)
    exp3 = run_experiment_3()
    exp4 = run_experiment_4(unique_users=unique_users, max_workers=max_workers)
    exp5 = run_experiment_5(stream=stream)

    total_elapsed = time.perf_counter() - t_start
    payload = {
        "seeds": {
            "data_seed": DATA_SEED,
            "exp1_seed_formula": "10000 + trial (trial=0..499, shared across all p)",
            "exp2_seed_formula": "20000 + trial (trial=0..99; 0..29 at 1M)",
            "exp3_seed": EXP3_SEED,
            "exp4_seed_formula": "100000 + trial (trial=0..999)",
            "exp5_seed": EXP5_SEED,
        },
        "total_runtime_seconds": total_elapsed,
        "experiment_1": exp1,
        "experiment_1_sql_verification": sql_verify,
        "experiment_2": exp2,
        "experiment_3": exp3,
        "experiment_4": exp4,
        "experiment_5": exp5,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results_path = REPORTS_DIR / "experiment_results.json"
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved structured results to {results_path}")
    print(f"Total runtime across all 5 experiments: {total_elapsed:.2f}s")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HyperLogLog Experiments 1-5.")
    parser.add_argument("--csv", type=Path, default=DATA_CSV_PATH, help="Input visit CSV.")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite database path.")
    parser.add_argument("--workers", type=int, default=None, help="Worker process count.")
    args = parser.parse_args()

    run_all_experiments(csv_path=args.csv, db_path=args.db, max_workers=args.workers)


if __name__ == "__main__":
    main()
