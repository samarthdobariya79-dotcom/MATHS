"""Plot average Count-Min Sketch error versus table width w and compare to (e / w) * N."""

from __future__ import annotations

import argparse
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from src.cms import CountMinSketch
    from src.data_gen import generate_logs
except ImportError:
    from cms import CountMinSketch
    from data_gen import generate_logs

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PLOT_PATH = PROJECT_ROOT / "reports" / "cms_error_vs_width.png"
DEFAULT_WIDTHS = (100, 500, 1000, 5000, 10000)


def evaluate_cms_widths(
    widths: tuple[int, ...] = DEFAULT_WIDTHS,
    n_events: int = 100_000,
    n_users: int = 10_000,
    zipf_a: float = 1.3,
    data_seed: int = 42,
    sketch_seed: int = 0,
    d: int = 5,
) -> list[dict[str, Any]]:
    """Measure average, 99th-percentile, and max CMS error across widths w with fixed d=5."""
    rows = generate_logs(n_events=n_events, n_users=n_users, zipf_a=zipf_a, seed=data_seed)
    stream = [r["user_id"] for r in rows]
    true_counts = Counter(stream)
    unique_items = list(true_counts.keys())

    results: list[dict[str, Any]] = []
    for w in widths:
        cms = CountMinSketch.from_iterable(stream, seed=sketch_seed, w=w, d=d)
        errors = np.array(
            [cms.query(item) - true_counts[item] for item in unique_items],
            dtype=np.float64,
        )
        bound = cms.epsilon * cms.total
        results.append(
            {
                "w": w,
                "d": cms.d,
                "epsilon": cms.epsilon,
                "bound": bound,
                "avg_error": float(np.mean(errors)),
                "p99_error": float(np.percentile(errors, 99)),
                "max_error": float(np.max(errors)),
                "memory_bytes": cms.memory_bytes(),
                "frac_within_bound": float(np.mean(errors <= bound)),
            }
        )
    return results


def plot_cms_error_vs_width(
    results: list[dict[str, Any]],
    output_path: Path = DEFAULT_PLOT_PATH,
    n_events: int = 100_000,
) -> Path:
    """Render and save the average CMS error vs width plot."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    widths = [r["w"] for r in results]
    avg_errors = [r["avg_error"] for r in results]
    p99_errors = [r["p99_error"] for r in results]
    bounds = [r["bound"] for r in results]
    d = results[0]["d"]

    fig, ax = plt.subplots(figsize=(8.5, 5.4), dpi=150)

    ax.loglog(
        widths,
        bounds,
        marker="s",
        linestyle="--",
        linewidth=2.0,
        color="#d95f02",
        label=r"Theoretical bound $(e / w) \cdot N$",
    )
    ax.loglog(
        widths,
        p99_errors,
        marker="^",
        linestyle=":",
        linewidth=1.8,
        color="#7570b3",
        label="Empirical 99th-percentile error",
    )
    ax.loglog(
        widths,
        avg_errors,
        marker="o",
        linestyle="-",
        linewidth=2.3,
        color="#1b9e77",
        label="Empirical average error (across all users)",
    )

    for w, avg_err, bnd in zip(widths, avg_errors, bounds):
        avg_label = f"{avg_err:.2f}" if avg_err < 10 else f"{avg_err:.1f}"
        ax.annotate(
            avg_label,
            xy=(w, avg_err),
            xytext=(0, -14),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#1b9e77",
        )
        ax.annotate(
            f"{bnd:.0f}",
            xy=(w, bnd),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#d95f02",
        )

    ax.set_xticks(widths)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0.05, 6500)
    ax.set_title(
        f"Count-Min Sketch Error vs. Width w (Zipf Stream, N={n_events:,}, d={d})",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Sketch Width w (number of columns per row, log scale)", fontsize=10.5)
    ax.set_ylabel("Overestimation Error (counts, log scale)", fontsize=10.5)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)

    fig.text(
        0.5,
        0.02,
        "Interpretation: Wider tables cut collisions roughly as 1/w, keeping average error >10x below the (e/w)*N bound.",
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#333333",
    )

    plt.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot CMS average error vs width w.")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_PLOT_PATH,
        help="Output PNG path (default: reports/cms_error_vs_width.png).",
    )
    parser.add_argument("--n-events", type=int, default=100_000, help="Stream length N.")
    parser.add_argument("--n-users", type=int, default=10_000, help="Distinct users.")
    parser.add_argument("--d", type=int, default=5, help="Fixed number of rows d (default: 5).")
    args = parser.parse_args()

    results = evaluate_cms_widths(n_events=args.n_events, n_users=args.n_users, d=args.d)
    out_path = plot_cms_error_vs_width(results, output_path=args.out, n_events=args.n_events)

    print(f"CMS Error vs. Width (N={args.n_events:,}, unique={args.n_users:,}, d={results[0]['d']})")
    print("=" * 94)
    print(
        f"{'w':>7} | {'epsilon':>10} | {'Bound eps*N':>11} | {'Avg Error':>10} | "
        f"{'P99 Error':>10} | {'Max Error':>10} | {'<= Bound':>9} | {'Memory':>10}"
    )
    print("-" * 94)
    for r in results:
        print(
            f"{r['w']:>7,} | {r['epsilon']:>10.6f} | {r['bound']:>11.1f} | "
            f"{r['avg_error']:>10.2f} | {r['p99_error']:>10.1f} | {r['max_error']:>10.1f} | "
            f"{r['frac_within_bound'] * 100:>8.2f}% | {r['memory_bytes']:>8,} B"
        )
    print("=" * 94)
    print(f"Saved plot to {out_path}")
    print("\nSimple explanation:")
    print(
        "Each row of the Count-Min Sketch hashes users into w buckets. When w is small (e.g., 100),\n"
        "many users share the same bucket, so counts pile up and inflate estimates. As w grows (up to\n"
        "10,000), collisions drop in proportion to 1/w, so average error falls sharply and stays well\n"
        "below the theoretical guarantee (e/w)*N because taking the minimum over d=5 rows filters\n"
        "out unlucky bucket collisions with heavy hitters."
    )


if __name__ == "__main__":
    main()
