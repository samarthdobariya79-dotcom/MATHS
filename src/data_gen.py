"""Synthetic visit log generator with Zipf-distributed user activity.

Generates realistic web visit logs with columns:
    visit_id, user_id, page, timestamp

Guarantees that every user in 1..n_users appears at least once so that the
true distinct user count is strictly equal to n_users.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

PAGES: tuple[str, ...] = (
    "/",
    "/home",
    "/products",
    "/products/featured",
    "/products/new",
    "/pricing",
    "/about",
    "/contact",
    "/blog",
    "/blog/getting-started",
    "/blog/engineering",
    "/docs",
    "/docs/api",
    "/docs/quickstart",
    "/search",
    "/cart",
    "/checkout",
    "/account",
    "/login",
    "/faq",
)

# Mild Zipf-like weights over the 20 pages so top-10 rankings are well-separated.
_PAGE_RANKS = np.arange(1, len(PAGES) + 1, dtype=np.float64)
_PAGE_PROBS = _PAGE_RANKS ** (-0.7)
_PAGE_PROBS /= _PAGE_PROBS.sum()
_PAGE_CDF = np.cumsum(_PAGE_PROBS)
_PAGE_CDF[-1] = 1.0

DEFAULT_START_DATE = datetime(2026, 1, 1, 0, 0, 0)
DAYS_SPAN = 30
SECONDS_PER_DAY = 86_400

# Precompute HH:MM:SS strings for fast timestamp formatting across 1M+ rows.
_HMS_TABLE: tuple[str, ...] = tuple(
    f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"
    for sec in range(SECONDS_PER_DAY)
)
_DAY_TABLE: tuple[str, ...] = tuple(
    (DEFAULT_START_DATE + timedelta(days=d)).strftime("%Y-%m-%d")
    for d in range(DAYS_SPAN)
)


def _generate_event_indices(
    n_events: int,
    n_users: int,
    zipf_a: float = 1.3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate sorted event arrays: (user_numbers, page_indices, ts_offsets)."""
    if n_users <= 0:
        raise ValueError(f"n_users must be positive, got {n_users}")
    if n_events < n_users:
        raise ValueError(
            f"n_events ({n_events}) must be >= n_users ({n_users}) so every user appears at least once"
        )
    if zipf_a <= 0:
        raise ValueError(f"zipf_a must be positive, got {zipf_a}")

    rng = np.random.default_rng(seed)

    # Truncated discrete power-law PMF on ranks 1..n_users.
    ranks = np.arange(1, n_users + 1, dtype=np.float64)
    weights = ranks ** (-zipf_a)
    user_cdf = np.cumsum(weights)
    user_cdf /= user_cdf[-1]
    user_cdf[-1] = 1.0

    # Guarantee each user appears at least once, then sample remaining events from Zipf PMF.
    n_remaining = n_events - n_users
    if n_remaining > 0:
        extra_ranks = np.searchsorted(user_cdf, rng.random(n_remaining), side="right")
        extra_ranks = np.minimum(extra_ranks, n_users - 1)
        all_ranks = np.concatenate([np.arange(n_users, dtype=np.int64), extra_ranks])
    else:
        all_ranks = np.arange(n_users, dtype=np.int64)

    # Map ranks to randomly permuted 1-based user IDs so heavy hitters are not sequential IDs.
    rank_to_user = rng.permutation(n_users) + 1
    user_nums = rank_to_user[all_ranks]

    # Sample pages across the 20 pages and uniform timestamps across 30 days.
    page_indices = np.searchsorted(_PAGE_CDF, rng.random(n_events), side="right")
    page_indices = np.minimum(page_indices, len(PAGES) - 1)
    ts_offsets = rng.integers(0, DAYS_SPAN * SECONDS_PER_DAY, size=n_events, dtype=np.int64)

    # Sort chronologically so visit_id 1..n_events increases with timestamp
    # and guaranteed user entries are spread naturally across the 30-day log.
    order = np.argsort(ts_offsets, kind="mergesort")
    return user_nums[order], page_indices[order], ts_offsets[order]


def generate_logs(
    n_events: int,
    n_users: int,
    zipf_a: float = 1.3,
    seed: int = 42,
    output_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Generate a synthetic visit log with Zipf-distributed user activity.

    Args:
        n_events: Total number of visit events to generate (must be >= n_users).
        n_users: Exact number of distinct users (each user appears at least once).
        zipf_a: Zipf exponent controlling activity skew (default 1.3).
        seed: Random seed for reproducibility (default 42).
        output_path: Optional CSV destination path. When provided, writes the CSV
            directly while still returning the generated records, or use
            ``save_logs_csv`` for low-memory streaming writes of large datasets.

    Returns:
        List of visit record dicts with keys:
        ``visit_id``, ``user_id``, ``page``, ``timestamp``.
    """
    user_nums, page_indices, ts_offsets = _generate_event_indices(
        n_events=n_events,
        n_users=n_users,
        zipf_a=zipf_a,
        seed=seed,
    )

    user_lookup = [f"user_{uid:05d}" for uid in range(n_users + 1)]
    day_idx = (ts_offsets // SECONDS_PER_DAY).tolist()
    sec_idx = (ts_offsets % SECONDS_PER_DAY).tolist()
    u_list = user_nums.tolist()
    p_list = page_indices.tolist()

    rows: list[dict[str, Any]] = [
        {
            "visit_id": idx + 1,
            "user_id": user_lookup[u_list[idx]],
            "page": PAGES[p_list[idx]],
            "timestamp": f"{_DAY_TABLE[day_idx[idx]]} {_HMS_TABLE[sec_idx[idx]]}",
        }
        for idx in range(n_events)
    ]

    if output_path is not None:
        _write_rows_to_csv(rows, Path(output_path))

    assert len({r["user_id"] for r in rows}) == n_users, (
        f"Expected {n_users} distinct users, got {len({r['user_id'] for r in rows})}"
    )
    return rows


def generate_ids(n_unique: int) -> list[str]:
    """Generate deterministic user ID strings ['user_000001', ...] for cardinality experiments."""
    if n_unique < 0:
        raise ValueError(f"n_unique must be non-negative, got {n_unique}")
    return [f"user_{i:06d}" for i in range(1, n_unique + 1)]


def _write_rows_to_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write an in-memory list of visit dicts to CSV efficiently."""
    path.parent.mkdir(parents=True, exist_ok=True)
    chunk_size = 50_000
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write("visit_id,user_id,page,timestamp\n")
        for start in range(0, len(rows), chunk_size):
            chunk = rows[start : start + chunk_size]
            f.writelines(
                f"{r['visit_id']},{r['user_id']},{r['page']},{r['timestamp']}\n"
                for r in chunk
            )


def save_logs_csv(
    output_path: str | Path,
    n_events: int,
    n_users: int,
    zipf_a: float = 1.3,
    seed: int = 42,
    chunk_size: int = 100_000,
) -> Path:
    """Generate visit logs and stream directly to CSV with low memory overhead."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    user_nums, page_indices, ts_offsets = _generate_event_indices(
        n_events=n_events,
        n_users=n_users,
        zipf_a=zipf_a,
        seed=seed,
    )
    user_lookup = [f"user_{uid:05d}" for uid in range(n_users + 1)]
    day_idx = (ts_offsets // SECONDS_PER_DAY).tolist()
    sec_idx = (ts_offsets % SECONDS_PER_DAY).tolist()
    u_list = user_nums.tolist()
    p_list = page_indices.tolist()

    with dest.open("w", encoding="utf-8", newline="") as f:
        f.write("visit_id,user_id,page,timestamp\n")
        for start in range(0, n_events, chunk_size):
            end = min(start + chunk_size, n_events)
            f.writelines(
                f"{idx + 1},{user_lookup[u_list[idx]]},{PAGES[p_list[idx]]},{_DAY_TABLE[day_idx[idx]]} {_HMS_TABLE[sec_idx[idx]]}\n"
                for idx in range(start, end)
            )
    distinct_count = int(np.unique(user_nums).size)
    assert distinct_count == n_users, f"Expected {n_users} distinct users, got {distinct_count}"
    return dest


def generate_standard_datasets(
    data_dir: str | Path = Path(__file__).resolve().parent.parent / "data",
    n_events: int = 1_000_000,
    user_counts: tuple[int, ...] = (1_000, 10_000, 100_000),
    zipf_a: float = 1.3,
    seed: int = 42,
) -> list[Path]:
    """Generate the standard CSV datasets in data/ for multiple user cardinalities."""
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for n_users in user_counts:
        out_path = out_dir / f"visits_{n_users}.csv"
        save_logs_csv(
            output_path=out_path,
            n_events=n_events,
            n_users=n_users,
            zipf_a=zipf_a,
            seed=seed,
        )
        generated.append(out_path)
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic visit log CSV datasets.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
        help="Directory where CSV files will be saved.",
    )
    parser.add_argument(
        "--n-events",
        type=int,
        default=1_000_000,
        help="Number of visit events per dataset (default: 1,000,000).",
    )
    parser.add_argument(
        "--n-users",
        type=int,
        nargs="+",
        default=[1_000, 10_000, 100_000],
        help="Distinct user counts to generate (default: 1000 10000 100000).",
    )
    parser.add_argument("--zipf-a", type=float, default=1.3, help="Zipf exponent (default: 1.3).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    args = parser.parse_args()

    paths = generate_standard_datasets(
        data_dir=args.data_dir,
        n_events=args.n_events,
        user_counts=tuple(args.n_users),
        zipf_a=args.zipf_a,
        seed=args.seed,
    )
    for p in paths:
        print(f"Generated {p}")


if __name__ == "__main__":
    main()
