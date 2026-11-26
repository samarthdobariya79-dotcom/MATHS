"""Unit and property tests for CountMinSketch and top_n."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest

from src.cms import CountMinSketch
from src.data_gen import generate_logs
from src.merge import top_n


def test_cms_never_underestimates() -> None:
    """1. CMS never underestimates (query >= true count) for all items."""
    rows = generate_logs(n_events=25_000, n_users=2_500, zipf_a=1.3, seed=42)
    stream = [r["user_id"] for r in rows]
    true_counts = Counter(stream)

    cms = CountMinSketch.from_iterable(stream, epsilon=0.002, delta=0.01, seed=0)
    assert cms.total == len(stream)

    for item, true_count in true_counts.items():
        est = cms.query(item)
        assert isinstance(est, int)
        assert est >= true_count

    # Unseen items should also be >= 0 (never negative).
    assert cms.query("never_seen_user") >= 0


def test_cms_zipf_100k_pac_bound() -> None:
    """2. For a Zipf stream of 100,000 events, >= (1 - delta) of items have error <= epsilon * N."""
    n_events = 100_000
    n_users = 10_000
    epsilon = 0.001
    delta = 0.01

    rows = generate_logs(n_events=n_events, n_users=n_users, zipf_a=1.3, seed=42)
    stream = [r["user_id"] for r in rows]
    true_counts = Counter(stream)

    cms = CountMinSketch.from_iterable(stream, epsilon=epsilon, delta=delta, seed=0)
    bound = epsilon * cms.total

    within_bound = sum(
        1 for item, true_count in true_counts.items() if (cms.query(item) - true_count) <= bound
    )
    fraction_within = within_bound / len(true_counts)

    assert cms.total == n_events
    assert fraction_within >= 1.0 - delta


def test_cms_merge_equals_combined_stream() -> None:
    """3. Merge of two CMS equals CMS of the combined stream (tables identical)."""
    rows = generate_logs(n_events=20_000, n_users=2_000, zipf_a=1.3, seed=7)
    stream = [r["user_id"] for r in rows]
    mid = len(stream) // 2

    cms_a = CountMinSketch.from_iterable(stream[:mid], epsilon=0.001, delta=0.01, seed=123)
    cms_b = CountMinSketch.from_iterable(stream[mid:], epsilon=0.001, delta=0.01, seed=123)
    cms_full = CountMinSketch.from_iterable(stream, epsilon=0.001, delta=0.01, seed=123)

    cms_a.merge(cms_b)

    assert np.array_equal(cms_a.table, cms_full.table)
    assert cms_a.total == cms_full.total
    for item in {f"user_{i:05d}" for i in range(1, 2001)}:
        assert cms_a.query(item) == cms_full.query(item)


def test_cms_dimensions_memory_and_hash_indexes() -> None:
    """Verify w = ceil(e/epsilon), d = ceil(ln(1/delta)), int64 dtype, and _hashes bounds."""
    epsilon = 0.001
    delta = 0.01
    cms = CountMinSketch(epsilon=epsilon, delta=delta, seed=5)

    assert cms.w == math.ceil(math.e / epsilon)
    assert cms.d == math.ceil(math.log(1.0 / delta))
    assert cms.table.shape == (cms.d, cms.w)
    assert cms.table.dtype == np.int64
    assert cms.memory_bytes() == cms.d * cms.w * 8

    idxs = cms._hashes("user_00001")
    assert len(idxs) == cms.d
    assert all(isinstance(col, int) and 0 <= col < cms.w for col in idxs)
    assert idxs == cms._hashes("user_00001")

    # Direct w, d specification computes epsilon = e / w.
    cms_direct = CountMinSketch(w=500, d=5, seed=0)
    assert cms_direct.w == 500
    assert cms_direct.d == 5
    assert cms_direct.epsilon == pytest.approx(math.e / 500)
    assert cms_direct.table.shape == (5, 500)


def test_cms_merge_raises_on_incompatible_sketches() -> None:
    """Merging CMS with mismatched d, w, or seed raises ValueError; wrong type raises TypeError."""
    base = CountMinSketch(epsilon=0.001, delta=0.01, seed=0)
    diff_w = CountMinSketch(epsilon=0.002, delta=0.01, seed=0)
    diff_d = CountMinSketch(epsilon=0.001, delta=0.001, seed=0)
    diff_seed = CountMinSketch(epsilon=0.001, delta=0.01, seed=1)
    diff_seed_type = CountMinSketch(epsilon=0.001, delta=0.01, seed="0")

    with pytest.raises(ValueError, match="dimensions"):
        base.merge(diff_w)
    with pytest.raises(ValueError, match="dimensions"):
        base.merge(diff_d)
    with pytest.raises(ValueError, match="seed"):
        base.merge(diff_seed)
    with pytest.raises(ValueError, match="seed"):
        base.merge(diff_seed_type)
    with pytest.raises(TypeError):
        base.merge("not-a-cms")  # type: ignore[arg-type]


def test_top_n_returns_highest_cms_estimates() -> None:
    """Verify top_n uses CMS estimates and returns the top-n unique candidates sorted descending."""
    cms = CountMinSketch(epsilon=0.0005, delta=0.01, seed=0)
    freqs = {f"item_{i}": (i + 1) * 10 for i in range(50)}
    for item, count in freqs.items():
        cms.update(item, count=count)

    # Pass candidates including duplicates to confirm deduplication and ordering.
    candidates = list(freqs.keys()) + ["item_49", "item_48"]
    result = top_n(cms, candidates, n=5)

    assert len(result) == 5
    assert [item for item, _ in result] == ["item_49", "item_48", "item_47", "item_46", "item_45"]
    assert all(result[i][1] >= result[i + 1][1] for i in range(len(result) - 1))
    assert top_n(cms, candidates, n=0) == []
