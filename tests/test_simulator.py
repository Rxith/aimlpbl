import pytest
from adaptive_cache.workload import Request, generate_trace, WORKLOADS
from adaptive_cache.policies import Entry, LRU, LFU, ML, SIEVE, S3FIFO
from adaptive_cache.simulator import simulate
from adaptive_cache.model import train_model


def trace(ids, sizes=None):
    sizes = sizes or {}
    return [Request(float(i), k, sizes.get(k, 1), 10.0) for i, k in enumerate(ids)]


def test_lru_hits_misses_and_eviction():
    result = simulate(trace([1, 2, 1, 3, 2]), 2, LRU())
    assert result.hit_flags == [False, False, True, False, False]
    assert result.evictions == [2, 1]
    assert result.metrics["backend_accesses"] == 4
    assert result.metrics["average_response_ms"] == 9
    assert result.metrics["hit_rate_pct"] == 20
    assert result.metrics["p95_response_ms"] == 11


def test_lfu_counts_and_lru_ties():
    result = simulate(trace([1, 1, 2, 3, 1, 2]), 2, LFU())
    assert result.evictions == [2, 3]
    assert result.hit_flags == [False, True, False, False, True, False]
    tied = simulate(trace([2, 1, 3]), 2, LFU())
    assert tied.evictions == [2]


def test_lfu_resets_count_after_reinsertion():
    result = simulate(trace([1, 2, 3, 1, 4]), 2, LFU())
    assert result.evictions == [1, 2, 3]

@pytest.mark.parametrize("policy", [LRU, LFU, SIEVE, S3FIFO])
def test_bytes_multiple_evictions_and_oversize_bypass(policy):
    result = simulate(trace([1, 2, 3, 4, 3], {1: 3, 2: 3, 3: 5, 4: 20}), 6, policy())
    assert result.evictions == [1, 2]
    assert result.occupancy_bytes == [3, 6, 5, 5, 5]
    assert result.hit_flags == [False, False, False, False, True]
    assert result.metrics["byte_hit_rate_pct"] == pytest.approx(100 * 5 / 36)
    assert result.metrics["cache_utilization_pct"] == pytest.approx(80)


def test_sieve_second_chance_and_hand_wrap():
    result = simulate(trace([1, 2, 3, 1, 4, 3, 4, 5, 6]), 3, SIEVE())
    # Skip 1, remove 2, then resume at 3. After skipping 3 and 4, wrap to 1.
    assert result.evictions == [2, 1, 3]
    assert result.hit_flags == [False, False, False, True, False, True, True, False, False]


def test_sieve_wraps_after_removing_newest_resident():
    result = simulate(trace([1, 2, 3, 1, 2, 4, 5]), 3, SIEVE())
    assert result.evictions == [3, 1]


def test_s3fifo_promotes_two_hits_but_evicts_one_hit():
    requests = trace([1, 1, 1, 2, 2, 3, 1], {1: 2, 2: 8, 3: 8})
    result = simulate(requests, 10, S3FIFO())
    assert result.evictions == [2]
    assert result.hit_flags == [False, True, True, False, True, False, True]


def test_s3fifo_ghost_hit_is_a_miss_and_enters_main():
    requests = trace([1, 2, 3, 1, 4, 5, 6, 1], {1: 20, 2: 180, 3: 20, 4: 160, 5: 20, 6: 20})
    result = simulate(requests, 200, S3FIFO())
    assert result.evictions == [1, 2, 3, 4]
    assert result.hit_flags == [False] * 7 + [True]
    assert result.metrics["backend_accesses"] == 7


def test_s3fifo_main_reinserts_and_spends_hit_credit():
    sizes = {1: 40, 2: 40, 3: 20, 4: 20, 5: 60, 6: 80}
    result = simulate(trace([1, 1, 1, 2, 2, 2, 3, 4, 1, 5, 6], sizes), 100, S3FIFO())
    # Both promotions reset their counters. Only 1 gets a hit while in main,
    # so it rotates past 2 once and gets evicted on the next main scan.
    assert result.evictions == [3, 4, 2, 5, 1]
    assert result.occupancy_bytes[-3:] == [100, 100, 80]


def test_s3fifo_selects_main_after_promotion_overflow_and_below_small_target():
    sizes = {1: 45, 2: 47, 3: 8, 4: 1, 5: 50}
    result = simulate(trace([1, 1, 1, 2, 2, 2, 3, 4, 5, 3], sizes), 100, S3FIFO())
    # Promotion puts 92 bytes in main. The next miss chooses main again
    # because the small queue holds only 9 bytes.
    assert result.evictions == [1, 2]
    assert result.occupancy_bytes[-4:] == [100, 56, 59, 59]
    assert result.hit_flags[-1]


def test_s3fifo_caps_hits_and_bounds_ghost_metadata():
    policy = S3FIFO()
    for key in (1, 2, 3, 1 << 128):
        entry = Entry(key, 20, 0, 0)
        policy.insert(entry)
        policy.hit(entry)
        assert policy.evict(200) == key
    # The metadata allowance holds two small IDs. The large ID is skipped.
    assert list(policy._ghost) == [2, 3]
    assert policy._ghost_bytes == 18
    revisited = Entry(2, 20, 0, 0)
    policy.insert(revisited)
    assert list(policy._ghost) == [3]
    for _ in range(5):
        policy.hit(revisited)
    assert revisited.frequency == 3
    policy.insert(Entry(1, 20, 0, 0))
    assert policy.evict(200) == 1  # Expired ID went to small, while 2 went to main.


@pytest.mark.parametrize("policy_class", [SIEVE, S3FIFO])
def test_queue_policy_starts_fresh_after_a_prior_run(policy_class):
    policy = policy_class()
    simulate(trace([1, 1, 2, 3], {1: 5, 2: 5, 3: 5}), 10, policy)

    requests = trace([3, 1, 1, 4, 2, 3], {1: 3, 2: 2, 3: 4, 4: 2})
    reused = simulate(requests, 7, policy)
    fresh = simulate(requests, 7, policy_class())
    assert reused.hit_flags == fresh.hit_flags
    assert not reused.hit_flags[0]
    assert reused.evictions == fresh.evictions
    assert reused.occupancy_bytes == fresh.occupancy_bytes


@pytest.mark.parametrize("kind", WORKLOADS)
def test_reproducible_workloads_and_capacity(kind):
    requests = generate_trace(kind, 400, 20, 5)
    assert requests == generate_trace(kind, 400, 20, 5)
    assert requests != generate_trace(kind, 400, 20, 6)
    for policy in (LRU(), LFU(), SIEVE(), S3FIFO()):
        result = simulate(requests, 10000, policy)
        assert max(result.occupancy_bytes) <= 10000
        assert result.metrics["hits"] + result.metrics["misses"] == 400
        assert simulate(requests, 10000, policy).hit_flags == result.hit_flags


def test_single_class_models_and_ml_capacity():
    requests = trace([1] * 60)
    model, metrics = train_model(requests, requests, horizon=3, trees=5)
    assert metrics["roc_auc"] is None
    result = simulate(trace([1, 2, 3, 4, 1]), 2, ML(model))
    assert max(result.occupancy_bytes) <= 2

@pytest.mark.parametrize("capacity", [0, -1])
def test_invalid_capacity(capacity):
    with pytest.raises(ValueError):
        simulate(trace([1]), capacity, LRU())


def test_invalid_trace():
    with pytest.raises(ValueError, match="stable"):
        simulate([Request(0, 1, 1, 1), Request(1, 1, 2, 1)], 2, LRU())
    with pytest.raises(ValueError, match="chronological"):
        simulate([Request(2, 1, 1, 1), Request(1, 2, 1, 1)], 2, LRU())
