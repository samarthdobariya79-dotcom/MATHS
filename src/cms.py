"""From-scratch Count-Min Sketch frequency estimator using NumPy and seeded BLAKE2b."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from typing import Any

import numpy as np

try:
    from src.hll import _seed_to_key
except ImportError:
    from hll import _seed_to_key


def _row_seed(seed: int | str | bytes, row_idx: int) -> int | str | bytes:
    """Derive a per-row seed: (seed + i) for integer seeds, or a suffixed variant."""
    if isinstance(seed, bool):
        raise TypeError("seed must be an int, str, or bytes, not bool")
    if isinstance(seed, int):
        return seed + row_idx
    if isinstance(seed, str):
        return f"{seed}:{row_idx}"
    if isinstance(seed, (bytes, bytearray)):
        return bytes(seed) + b":" + str(row_idx).encode("ascii")
    raise TypeError(f"Unsupported seed type: {type(seed).__name__}")


class CountMinSketch:
    """Probabilistic frequency table using the Count-Min Sketch algorithm."""

    def __init__(
        self,
        epsilon: float = 0.001,
        delta: float = 0.01,
        seed: int | str | bytes = 0,
        w: int | None = None,
        d: int | None = None,
    ) -> None:
        if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or epsilon <= 0:
            raise ValueError(f"epsilon must be a positive number, got {epsilon!r}")
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not (0 < delta < 1):
            raise ValueError(f"delta must be in (0, 1), got {delta!r}")
        if isinstance(seed, bool) or not isinstance(seed, (int, str, bytes, bytearray)):
            raise TypeError(f"seed must be an int, str, or bytes, got {type(seed).__name__}")

        if w is not None:
            if isinstance(w, bool) or not isinstance(w, int) or w <= 0:
                raise ValueError(f"w must be a positive integer, got {w!r}")
            self.w: int = w
            self.epsilon: float = math.e / self.w
        else:
            self.epsilon = float(epsilon)
            self.w = int(math.ceil(math.e / self.epsilon))

        if d is not None:
            if isinstance(d, bool) or not isinstance(d, int) or d <= 0:
                raise ValueError(f"d must be a positive integer, got {d!r}")
            self.d: int = d
            self.delta: float = math.exp(-self.d)
        else:
            self.delta = float(delta)
            self.d = max(1, int(math.ceil(math.log(1.0 / self.delta))))

        self.seed: int | str | bytes = bytes(seed) if isinstance(seed, bytearray) else seed
        self.table: np.ndarray = np.zeros((self.d, self.w), dtype=np.int64)
        self.total: int = 0
        self._row_keys: tuple[bytes, ...] = tuple(
            _seed_to_key(_row_seed(self.seed, row_idx)) for row_idx in range(self.d)
        )

    def _hashes(self, item: Any) -> list[int]:
        """Return d column indexes (one per row), using blake2b keyed by (seed + i) mod w."""
        data = item.encode("utf-8") if isinstance(item, str) else str(item).encode("utf-8")
        width = self.w
        return [
            int.from_bytes(hashlib.blake2b(data, digest_size=8, key=key).digest(), "little") % width
            for key in self._row_keys
        ]

    def update(self, item: Any, count: int = 1) -> None:
        """Increment the sketch counters for ``item`` by ``count`` (non-negative)."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"count must be a non-negative integer, got {count!r}")
        for row, col in enumerate(self._hashes(item)):
            self.table[row, col] += count
        self.total += count

    def query(self, item: Any) -> int:
        """Return the minimum counter across all d rows (guaranteed upper bound)."""
        cols = self._hashes(item)
        return int(min(self.table[row, col] for row, col in enumerate(cols)))

    def merge(self, other: CountMinSketch) -> None:
        """Merge another Count-Min Sketch into this one in place."""
        if not isinstance(other, CountMinSketch):
            raise TypeError(f"Expected a CountMinSketch instance, got {type(other).__name__}")
        if self.d != other.d or self.w != other.w:
            raise ValueError(
                f"Cannot merge sketches with different dimensions: "
                f"({self.d}, {self.w}) != ({other.d}, {other.w})"
            )
        if self.seed != other.seed or self._row_keys != other._row_keys:
            raise ValueError(
                f"Cannot merge sketches with different seed: {self.seed!r} != {other.seed!r}"
            )

        np.add(self.table, other.table, out=self.table)
        self.total += other.total

    def memory_bytes(self) -> int:
        """Return the size of the counter table in bytes."""
        return int(self.table.nbytes)

    @classmethod
    def from_iterable(
        cls,
        items: Iterable[Any],
        epsilon: float = 0.001,
        delta: float = 0.01,
        seed: int | str | bytes = 0,
        w: int | None = None,
        d: int | None = None,
    ) -> CountMinSketch:
        """Create a Count-Min Sketch populated from an iterable of items."""
        sketch = cls(epsilon=epsilon, delta=delta, seed=seed, w=w, d=d)
        for item in items:
            sketch.update(item)
        return sketch

    def __repr__(self) -> str:
        return (
            f"CountMinSketch(w={self.w}, d={self.d}, "
            f"epsilon={self.epsilon:.6g}, delta={self.delta:.6g}, seed={self.seed!r})"
        )
