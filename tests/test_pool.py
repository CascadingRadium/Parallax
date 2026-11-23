from __future__ import annotations

import pytest

from parallax.walk.pool import ChunkPool


def test_a_vote_splits_relevance_over_distinct_chunks():
    pool = ChunkPool()
    pool.vote(["a", "b", "a"], 0.8)
    assert pool.weight("a") == pytest.approx(0.4) and pool.weight("b") == pytest.approx(0.4)


def test_votes_add_up():
    pool = ChunkPool()
    pool.vote(["a"], 0.5)
    pool.vote(["a", "b"], 1.0)
    assert pool.weight("a") == pytest.approx(1.0) and pool.weight("b") == pytest.approx(0.5)


def test_an_empty_vote_changes_nothing():
    pool = ChunkPool()
    pool.vote([], 1.0)
    assert len(pool) == 0 and pool.top(5) == []


def test_weight_of_an_unknown_chunk_is_zero_and_does_not_add_it():
    pool = ChunkPool()
    assert pool.weight("ghost") == 0.0
    assert len(pool) == 0


def test_top_is_ordered_by_weight_and_capped_at_k():
    pool = ChunkPool()
    pool.vote(["low"], 0.2)
    pool.vote(["high"], 0.9)
    pool.vote(["mid"], 0.5)
    assert pool.top(2) == ["high", "mid"]
    assert pool.top(10) == ["high", "mid", "low"]
    assert pool.top(0) == []


def test_len_counts_distinct_chunks():
    pool = ChunkPool()
    pool.vote(["a", "b"], 1.0)
    pool.vote(["b", "c"], 1.0)
    assert len(pool) == 3
