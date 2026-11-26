from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from src.hll import HyperLogLog, hash_items


def test_empty_sketch_estimates_zero() -> None:
    """1. An empty HyperLogLog sketch should estimate ~0."""
    hll = HyperLogLog(p=14, seed=0)
    est = hll.estimate()
    assert isinstance(est, float)
    assert est == pytest.approx(0.0, abs=1e-9)


def test_duplicate_single_item_estimates_one() -> None:
    """2. Adding the exact same item 1000 times should estimate ~1."""
    hll = HyperLogLog(p=14, seed=0)
    for _ in range(1000):
        hll.add("same-user-id")
    est = hll.estimate()
    assert est == pytest.approx(1.0, abs=0.05)


def test_accuracy_10k_unique_items() -> None:
    """3. 10,000 unique items with p=14 should have relative error below 3%."""
    n = 10_000
    hll = HyperLogLog.from_iterable((f"item-{i}" for i in range(n)), p=14, seed=0)
    rel_error = abs(hll.estimate() - n) / n
    assert rel_error < 0.03


def test_accuracy_100k_unique_items() -> None:
    """4. 100,000 unique items with p=14 should have relative error below 3%."""
    n = 100_000
    hll = HyperLogLog.from_iterable((f"item-{i}" for i in range(n)), p=14, seed=0)
    rel_error = abs(hll.estimate() - n) / n
    assert rel_error < 0.03


def test_merge_matches_union_registers_exactly() -> None:
    """5. Merging sketch(A) and sketch(B) yields registers equal to sketch(A | B)."""
    set_a = {f"user-{i}" for i in range(0, 6_000)}
    set_b = {f"user-{i}" for i in range(3_000, 9_500)}  # overlaps on 3,000..5,999

    sketch_a = HyperLogLog.from_iterable(set_a, p=14, seed=42)
    sketch_b = HyperLogLog.from_iterable(set_b, p=14, seed=42)
    sketch_union = HyperLogLog.from_iterable(set_a | set_b, p=14, seed=42)

    sketch_a.merge(sketch_b)

    assert np.array_equal(sketch_a.registers, sketch_union.registers)
    assert sketch_a.estimate() == sketch_union.estimate()


def test_merge_raises_on_different_p_or_seed() -> None:
    """6. Merging sketches with mismatched precision p or seed should raise."""
    base = HyperLogLog(p=14, seed=0)
    diff_p = HyperLogLog(p=12, seed=0)
    diff_seed = HyperLogLog(p=14, seed=1)
    diff_seed_type = HyperLogLog(p=14, seed="0")

    with pytest.raises(ValueError, match="precision"):
        base.merge(diff_p)

    with pytest.raises(ValueError, match="seed"):
        base.merge(diff_seed)

    with pytest.raises(ValueError, match="seed"):
        base.merge(diff_seed_type)

    with pytest.raises(TypeError):
        base.merge("not-an-hll")  # type: ignore[arg-type]


def test_add_hashes_matches_add_hash_loop() -> None:
    """7. Vectorised add_hashes gives the exact same registers as calling add_hash in a loop."""
    items = [f"user_{i:06d}" for i in range(5_000)]
    hashes = hash_items(items, seed=7)
    assert hashes.dtype == np.uint64
    assert hashes.shape == (len(items),)

    # Include boundary bit patterns across all 64 bits to test integer bit_length accuracy.
    edge_hashes = np.array(
        [
            0,
            1,
            (1 << 59) - 1,
            1 << 59,
            (1 << 60) - 1,
            (1 << 64) - 1,
        ],
        dtype=np.uint64,
    )
    all_hashes = np.concatenate([hashes, edge_hashes])

    for p in (4, 10, 14):
        hll_loop = HyperLogLog(p=p, seed=7)
        for h in all_hashes:
            hll_loop.add_hash(int(h))

        hll_vec = HyperLogLog(p=p, seed=7)
        hll_vec.add_hashes(all_hashes)

        assert np.array_equal(hll_vec.registers, hll_loop.registers)


def test_rho_bit_extraction_edge_cases() -> None:
    """8. Verify bucket index j and rho edge cases including all-zero tail (rho = 64 - p + 1)."""
    p = 14
    rem_bits = 64 - p  # 50
    hll = HyperLogLog(p=p, seed=0)

    # All 64 bits zero -> j = 0, remaining 50 bits all 0 -> rho = (64 - p) + 1 = 51
    hll.add_hash(0)
    assert hll.registers[0] == rem_bits + 1

    # Bucket j = 5, remaining bits MSB = 1 -> leading zeros = 0 -> rho = 1
    hll.add_hash((5 << rem_bits) | (1 << (rem_bits - 1)))
    assert hll.registers[5] == 1

    # Bucket j = 5, remaining bits = 1 -> 49 leading zeros -> rho = 50
    hll.add_hash((5 << rem_bits) | 1)
    assert hll.registers[5] == rem_bits

    # Vectorised path handles all-zero tail identically.
    hll_vec = HyperLogLog(p=p, seed=0)
    hll_vec.add_hashes(np.array([0], dtype=np.uint64))
    assert hll_vec.registers[0] == rem_bits + 1


@pytest.mark.parametrize("bad_p", [3, 17, 0, -5, 14.0, "14", True])
def test_invalid_precision_raises_value_error(bad_p: object) -> None:
    """Only integers from 4 to 16 are allowed for p."""
    with pytest.raises(ValueError):
        HyperLogLog(p=bad_p)  # type: ignore[arg-type]


def test_register_array_metadata_and_helpers() -> None:
    """Verify register array dtype, memory_bytes, standard_error, and valid p bounds."""
    for p in (4, 5, 6, 14, 16):
        hll = HyperLogLog(p=p, seed=7)
        m = 2**p
        assert hll.m == m
        assert hll.registers.dtype == np.uint8
        assert hll.registers.shape == (m,)
        assert hll.memory_bytes() == m
        assert hll.standard_error() == pytest.approx(1.04 / math.sqrt(m))


def test_hash_uses_keyed_blake2b_and_matches_hash_items() -> None:
    """_hash uses 64-bit BLAKE2b with key=seed.to_bytes(8, 'little') and matches hash_items."""
    hll0 = HyperLogLog(p=14, seed=0)
    hll1 = HyperLogLog(p=14, seed=1)

    h0 = hll0._hash("alpha")
    h1 = hll1._hash("alpha")
    expected = int.from_bytes(
        hashlib.blake2b(b"alpha", digest_size=8, key=(0).to_bytes(8, "little")).digest(),
        "little",
    )

    assert isinstance(h0, int)
    assert 0 <= h0 < (1 << 64)
    assert h0 == expected
    assert h0 == int(hash_items(["alpha"], seed=0)[0])
    assert h0 != h1


def test_small_range_correction_flag_and_alpha_constants() -> None:
    """Verify small_range_correction flag toggles linear counting and alpha_m branches run."""
    hll_small = HyperLogLog.from_iterable((f"u_{i}" for i in range(10)), p=14, seed=0)
    est_lc = hll_small.estimate(small_range_correction=True)
    est_raw = hll_small.estimate(small_range_correction=False)
    assert est_lc == pytest.approx(10.0, abs=0.5)
    assert est_raw > 10_000.0

    for p in (4, 5, 6):
        hll = HyperLogLog.from_iterable(range(500), p=p, seed=123)
        est = hll.estimate()
        assert isinstance(est, float)
        assert est > 0.0
