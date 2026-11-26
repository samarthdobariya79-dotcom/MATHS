"""Demo comparing HyperLogLog accuracy and memory against an exact Python set via tracemalloc."""

from __future__ import annotations

import tracemalloc

try:
    from src.hll import HyperLogLog
except ImportError:
    from hll import HyperLogLog


def _format_bytes(num_bytes: int) -> str:
    """Format a byte count into a human-readable string."""
    if num_bytes < 1024:
        return f"{num_bytes:,} B"
    if num_bytes < 1024**2:
        return f"{num_bytes:,} B ({num_bytes / 1024:.1f} KiB)"
    return f"{num_bytes:,} B ({num_bytes / (1024**2):.2f} MiB)"


def run_demo() -> None:
    """Compare HyperLogLog accuracy and memory usage against an exact Python set."""
    p = 14
    seed = 0
    counts = [100, 1_000, 10_000, 100_000, 1_000_000]

    sample_hll = HyperLogLog(p=p, seed=seed)
    print(
        f"HyperLogLog Demo (p={p}, m={sample_hll.m:,} registers, "
        f"theoretical SE={sample_hll.standard_error() * 100:.2f}%)"
    )
    print("=" * 104)
    header = (
        f"{'True Count':>12} | {'HLL Estimate':>14} | {'Rel Error':>10} | "
        f"{'HLL Memory':>20} | {'Set Memory (tracemalloc)':>26} | {'Savings':>8}"
    )
    print(header)
    print("-" * 104)

    for n in counts:
        hll = HyperLogLog(p=p, seed=seed)
        for i in range(n):
            hll.add(f"user_{i}")

        # Measure the Python set plus every stored string ID using tracemalloc.
        tracemalloc.start()
        exact_set: set[str] = {f"user_{i}" for i in range(n)}
        set_bytes, _peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        true_count = len(exact_set)
        del exact_set

        estimate = hll.estimate()
        rel_error = abs(estimate - true_count) / true_count

        hll_bytes = hll.memory_bytes()
        savings_ratio = set_bytes / hll_bytes

        print(
            f"{true_count:>12,} | {estimate:>14,.1f} | {rel_error * 100:>9.2f}% | "
            f"{_format_bytes(hll_bytes):>20} | {_format_bytes(set_bytes):>26} | "
            f"{savings_ratio:>7.1f}x"
        )

    print("=" * 104)
    print(
        "Note: HLL Memory is registers.nbytes (fixed NumPy uint8 array); "
        "Set Memory is measured via tracemalloc (set hash table + stored ID strings)."
    )


if __name__ == "__main__":
    run_demo()
