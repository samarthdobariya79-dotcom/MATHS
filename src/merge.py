"""Distributed sketch merging demo (HyperLogLog + Count-Min Sketch) and top-N extraction."""

from __future__ import annotations

import argparse
import csv
import heapq
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

try:
    from src.cms import CountMinSketch
    from src.data_gen import generate_logs
    from src.hll import HyperLogLog
except ImportError:
    from cms import CountMinSketch
    from data_gen import generate_logs
    from hll import HyperLogLog

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "visits_100000.csv"


def top_n(
    cms: CountMinSketch,
    candidate_items: Iterable[Any],
    n: int = 20,
) -> list[tuple[Any, int]]:
    """Return the ``n`` items with the highest Count-Min Sketch estimates using a min-heap."""
    if n <= 0:
        return []

    heap: list[tuple[int, int, Any]] = []
    seen: set[Any] = set()

    for idx, item in enumerate(candidate_items):
        if item in seen:
            continue
        seen.add(item)

        est = cms.query(item)
        # Negate idx so earlier items survive ties when min-heap evicts the smallest entry.
        key = (est, -idx)
        if len(heap) < n:
            heapq.heappush(heap, (est, -idx, item))
        elif key > (heap[0][0], heap[0][1]):
            heapq.heapreplace(heap, (est, -idx, item))

    ordered = sorted(heap, key=lambda entry: (-entry[0], -entry[1]))
    return [(item, est) for est, _neg_idx, item in ordered]


def _load_user_stream(
    csv_path: Path | None,
    n_events: int,
    n_users: int,
    seed: int,
) -> list[str]:
    """Load user_id stream from CSV if present, otherwise generate a synthetic Zipf stream."""
    if csv_path is not None and csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            return [row["user_id"] for row in reader]

    rows = generate_logs(n_events=n_events, n_users=n_users, zipf_a=1.3, seed=seed)
    return [r["user_id"] for r in rows]


def run_merge_demo(
    csv_path: Path | None = DEFAULT_CSV_PATH,
    n_events: int = 100_000,
    n_users: int = 10_000,
    data_seed: int = 42,
    sketch_seed: int = 0,
    p: int = 14,
    epsilon: float = 0.001,
    delta: float = 0.01,
) -> dict[str, Any]:
    """Split a visit stream across two servers, build HLL & CMS on each, merge, and verify."""
    stream = _load_user_stream(csv_path, n_events=n_events, n_users=n_users, seed=data_seed)
    mid = len(stream) // 2
    server_a = stream[:mid]
    server_b = stream[mid:]

    # Build server-local sketches
    hll_a = HyperLogLog.from_iterable(server_a, p=p, seed=sketch_seed)
    hll_b = HyperLogLog.from_iterable(server_b, p=p, seed=sketch_seed)
    cms_a = CountMinSketch.from_iterable(server_a, epsilon=epsilon, delta=delta, seed=sketch_seed)
    cms_b = CountMinSketch.from_iterable(server_b, epsilon=epsilon, delta=delta, seed=sketch_seed)

    # Build single-stream reference sketches
    hll_full = HyperLogLog.from_iterable(stream, p=p, seed=sketch_seed)
    cms_full = CountMinSketch.from_iterable(stream, epsilon=epsilon, delta=delta, seed=sketch_seed)

    hll_a_before = hll_a.estimate()
    hll_b_before = hll_b.estimate()

    # Merge Server B into Server A
    hll_merged = HyperLogLog(p=p, seed=sketch_seed)
    hll_merged.registers[:] = hll_a.registers
    hll_merged.merge(hll_b)

    cms_merged = CountMinSketch(epsilon=epsilon, delta=delta, seed=sketch_seed)
    cms_merged.table[:] = cms_a.table
    cms_merged.total = cms_a.total
    cms_merged.merge(cms_b)

    hll_registers_equal = bool(np.array_equal(hll_merged.registers, hll_full.registers))
    hll_est_merged = hll_merged.estimate()
    hll_est_full = hll_full.estimate()

    cms_tables_equal = bool(np.array_equal(cms_merged.table, cms_full.table))
    cms_total_equal = cms_merged.total == cms_full.total

    exact_counts = Counter(stream)
    candidates = list(exact_counts.keys())
    cms_top20 = top_n(cms_merged, candidates, n=20)
    exact_top20 = exact_counts.most_common(20)

    cms_queries_match = all(cms_merged.query(u) == cms_full.query(u) for u in candidates)
    cms_top20_users = {u for u, _ in cms_top20}
    exact_top20_users = {u for u, _ in exact_top20}
    top20_overlap_count = len(cms_top20_users & exact_top20_users)
    top20_exact_rank_matches = sum(
        1 for (cu, _), (eu, _) in zip(cms_top20, exact_top20) if cu == eu
    )

    print("Distributed Merge Demo (Server A + Server B vs Full Stream)")
    print("=" * 78)
    print(f"Total events           : {len(stream):,} (A={len(server_a):,}, B={len(server_b):,})")
    print(f"True distinct users    : {len(exact_counts):,}")
    print("-" * 78)
    print("HyperLogLog (p=%d, m=%d, memory=%s B):" % (p, hll_full.m, f"{hll_full.memory_bytes():,}"))
    print(f"  Server A estimate    : {hll_a_before:,.2f}")
    print(f"  Server B estimate    : {hll_b_before:,.2f}")
    print(f"  Naive sum (A + B)    : {hll_a_before + hll_b_before:,.2f}  (double-counts overlap)")
    print(f"  Merged estimate      : {hll_est_merged:,.2f}")
    print(f"  Full-stream estimate : {hll_est_full:,.2f}")
    print(f"  Registers identical? : {hll_registers_equal}")
    print("-" * 78)
    print(
        f"Count-Min Sketch (w={cms_full.w}, d={cms_full.d}, "
        f"memory={cms_full.memory_bytes():,} B, eps={epsilon}, delta={delta}):"
    )
    print(f"  Merged total (N)     : {cms_merged.total:,} vs Full: {cms_full.total:,}")
    print(f"  Tables identical?    : {cms_tables_equal}")
    print(f"  All queries equal?   : {cms_queries_match}")
    print(f"  Top-20 set matches   : {top20_overlap_count}/20 (exact rank order matches: {top20_exact_rank_matches}/20)")
    print("-" * 78)
    print("Top-20 Heavy Hitters (Merged CMS vs Exact):")
    print(f"{'Rank':>4} | {'CMS User':<12} | {'CMS Est':>9} | {'True(User)':>10} | {'Exact Top User':<14} | {'Exact':>7}")
    for rank, ((c_user, c_est), (e_user, e_cnt)) in enumerate(zip(cms_top20, exact_top20), start=1):
        print(
            f"{rank:>4} | {c_user:<12} | {c_est:>9,} | {exact_counts[c_user]:>10,} | "
            f"{e_user:<14} | {e_cnt:>7,}"
        )
    print("=" * 78)

    return {
        "n_events": len(stream),
        "true_distinct": len(exact_counts),
        "hll_a_est": hll_a_before,
        "hll_b_est": hll_b_before,
        "hll_merged_est": hll_est_merged,
        "hll_full_est": hll_est_full,
        "hll_registers_equal": hll_registers_equal,
        "cms_tables_equal": cms_tables_equal,
        "cms_total_equal": cms_total_equal,
        "cms_queries_match": cms_queries_match,
        "top20_overlap_count": top20_overlap_count,
        "top20_exact_rank_matches": top20_exact_rank_matches,
        "cms_top20": cms_top20,
        "exact_top20": exact_top20,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo merging distributed HLL and CMS sketches.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH, help="Optional CSV input path.")
    parser.add_argument("--n-events", type=int, default=100_000, help="Fallback synthetic stream size.")
    parser.add_argument("--n-users", type=int, default=10_000, help="Fallback distinct users.")
    parser.add_argument("--seed", type=int, default=0, help="Sketch hash seed.")
    args = parser.parse_args()

    run_merge_demo(
        csv_path=args.csv,
        n_events=args.n_events,
        n_users=args.n_users,
        sketch_seed=args.seed,
    )


if __name__ == "__main__":
    main()
