"""From-scratch HyperLogLog cardinality estimator using NumPy and seeded BLAKE2b."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from typing import Any

import numpy as np


def _seed_to_key(seed: int | str | bytes) -> bytes:
    """Convert a seed into a valid BLAKE2b key (<= 64 bytes), using 8-byte little-endian for ints."""
    if isinstance(seed, bool):
        raise TypeError("seed must be an int, str, or bytes, not bool")
    if isinstance(seed, int):
        if 0 <= seed < (1 << 64):
            return seed.to_bytes(8, "little")
        try:
            return seed.to_bytes(32, "little", signed=True)
        except OverflowError:
            return hashlib.blake2b(str(seed).encode("ascii"), digest_size=32).digest()
    if isinstance(seed, str):
        raw = seed.encode("utf-8")
        return raw if len(raw) <= 64 else hashlib.blake2b(raw, digest_size=32).digest()
    if isinstance(seed, (bytes, bytearray)):
        raw = bytes(seed)
        return raw if len(raw) <= 64 else hashlib.blake2b(raw, digest_size=32).digest()
    raise TypeError(f"Unsupported seed type: {type(seed).__name__}")


def _alpha_m(m: int) -> float:
    """Return the HyperLogLog bias-correction constant alpha_m for m registers."""
    if m == 16:
        return 0.673
    if m == 32:
        return 0.697
    if m == 64:
        return 0.709
    return 0.7213 / (1.0 + 1.079 / m)


def hash_items(items: Iterable[Any], seed: int | str | bytes = 0) -> np.ndarray:
    """Hash an iterable of items into a NumPy uint64 array using seeded 64-bit BLAKE2b.

    This allows one hash pass per seed to be reused across multiple HLL precisions ``p``.
    """
    key = _seed_to_key(seed)
    blake2b = hashlib.blake2b
    digests = [
        blake2b(
            item.encode("utf-8") if isinstance(item, str) else str(item).encode("utf-8"),
            digest_size=8,
            key=key,
        ).digest()
        for item in items
    ]
    if not digests:
        return np.empty(0, dtype=np.uint64)
    return np.frombuffer(b"".join(digests), dtype=np.dtype("<u8")).copy()


class HyperLogLog:
    """Probabilistic cardinality estimator using the HyperLogLog algorithm."""

    def __init__(self, p: int = 14, seed: int | str | bytes = 0) -> None:
        if isinstance(p, bool) or not isinstance(p, int) or not (4 <= p <= 16):
            raise ValueError(f"Precision p must be an integer from 4 to 16, got {p!r}")

        self.p: int = p
        self.seed: int | str | bytes = bytes(seed) if isinstance(seed, bytearray) else seed
        self.m: int = 1 << p
        self.registers: np.ndarray = np.zeros(self.m, dtype=np.uint8)

        self._key: bytes = _seed_to_key(self.seed)
        self._rem_bits: int = 64 - p
        self._rem_mask: int = (1 << self._rem_bits) - 1
        self._alpha: float = _alpha_m(self.m)

    def _hash(self, item: Any) -> int:
        """Hash an item to a 64-bit unsigned integer using BLAKE2b keyed by seed."""
        data = item.encode("utf-8") if isinstance(item, str) else str(item).encode("utf-8")
        digest = hashlib.blake2b(data, digest_size=8, key=self._key).digest()
        return int.from_bytes(digest, "little")

    def add(self, item: Any) -> None:
        """Hash a single item and insert it into the HyperLogLog sketch."""
        self.add_hash(self._hash(item))

    def add_hash(self, h: int) -> None:
        """Insert a precomputed 64-bit unsigned hash into the HyperLogLog sketch."""
        j = h >> self._rem_bits
        w = h & self._rem_mask
        # w has (64 - p) bits; if w == 0, bit_length() is 0 so rho = (64 - p) + 1.
        rho = self._rem_bits - w.bit_length() + 1
        if rho > self.registers[j]:
            self.registers[j] = rho

    def add_hashes(self, hashes: np.ndarray | Iterable[int]) -> None:
        """Vectorised insertion of a NumPy uint64 array of precomputed 64-bit hashes."""
        arr = np.asarray(hashes, dtype=np.uint64)
        if arr.size == 0:
            return

        j = (arr >> np.uint64(self._rem_bits)).astype(np.intp, copy=False)
        w = arr & np.uint64(self._rem_mask)

        # Compute exact bit_length of each (64 - p)-bit integer without float64 precision loss.
        bit_lengths = np.zeros(w.shape, dtype=np.uint8)
        v = w.copy()
        for shift in (32, 16, 8, 4, 2, 1):
            has_high = (v >> np.uint64(shift)) != 0
            bit_lengths += np.where(has_high, np.uint8(shift), np.uint8(0))
            v = np.where(has_high, v >> np.uint64(shift), v)
        bit_lengths += (v != 0).astype(np.uint8)

        rho = np.uint8(self._rem_bits) - bit_lengths + np.uint8(1)
        np.maximum.at(self.registers, j, rho)

    def estimate(self, small_range_correction: bool = True) -> float:
        """Estimate the number of distinct items added so far.

        Args:
            small_range_correction: When True (default), apply linear counting when
                raw estimate <= 2.5 * m and empty registers V > 0.
        """
        inv_powers = 2.0 ** (-self.registers.astype(np.float64))
        raw_estimate = self._alpha * (self.m ** 2) / float(np.sum(inv_powers))

        if small_range_correction and raw_estimate <= 2.5 * self.m:
            zero_registers = int(np.count_nonzero(self.registers == 0))
            if zero_registers > 0:
                return float(self.m * math.log(self.m / zero_registers))

        return float(raw_estimate)

    def standard_error(self) -> float:
        """Return the theoretical relative standard error (1.04 / sqrt(m))."""
        return float(1.04 / math.sqrt(self.m))

    def memory_bytes(self) -> int:
        """Return the size of the registers array in bytes."""
        return int(self.registers.nbytes)

    def merge(self, other: HyperLogLog) -> None:
        """Merge another HyperLogLog sketch into this one in place."""
        if not isinstance(other, HyperLogLog):
            raise TypeError(f"Expected a HyperLogLog instance, got {type(other).__name__}")
        if self.p != other.p:
            raise ValueError(f"Cannot merge sketches with different precision: {self.p} != {other.p}")
        if self.seed != other.seed or self._key != other._key:
            raise ValueError(f"Cannot merge sketches with different seed: {self.seed!r} != {other.seed!r}")

        np.maximum(self.registers, other.registers, out=self.registers)

    @classmethod
    def from_iterable(
        cls,
        items: Iterable[Any],
        p: int = 14,
        seed: int | str | bytes = 0,
    ) -> HyperLogLog:
        """Create a HyperLogLog sketch populated from an iterable of items."""
        sketch = cls(p=p, seed=seed)
        for item in items:
            sketch.add(item)
        return sketch

    def __repr__(self) -> str:
        return f"HyperLogLog(p={self.p}, m={self.m}, seed={self.seed!r})"
