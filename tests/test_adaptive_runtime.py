import time

import torch

from transformers.adaptive_runtime import (
    AdaptiveBatcher,
    AdaptiveRuntime,
    AdaptiveScheduler,
    CacheBudgetManager,
    DecodingController,
    PerformanceAttributor,
    RuntimeConfig,
    RuntimeRequest,
)


def test_cache_estimate_and_budget():
    estimate = CacheBudgetManager.estimate_bytes(2, 4, 8, 10, 2)
    assert estimate == 2560
    manager = CacheBudgetManager()
    assert manager.admit(estimate, estimate)
    assert not manager.admit(estimate + 1, estimate)
    assert CacheBudgetManager.estimate_bytes(2, 4, 8, 10, 4, 2) == estimate * 4


def test_batching_padding_and_order_restore():
    requests = [
        RuntimeRequest(torch.ones((1, 5), dtype=torch.long), 2, "b"),
        RuntimeRequest(torch.ones((1, 2), dtype=torch.long), 2, "a"),
    ]
    assert [len(batch) for batch in AdaptiveBatcher(6).make_batches(requests)] == [1, 1]
    assert AdaptiveBatcher.padding_ratio([2, 4]) == 0.25
    assert AdaptiveBatcher.restore(["B", "A"], requests) == ["B", "A"]


def test_scheduler_and_decoding_cancellation():
    scheduler = AdaptiveScheduler(RuntimeConfig(max_concurrency=1))
    request = RuntimeRequest([1], 4)
    assert scheduler.admit(timeout=0)
    scheduler.observe(1.0, 10)
    assert scheduler.ewma_seconds_per_token > 0
    scheduler.release()
    request.cancelled.set()
    assert DecodingController(request).check(0) == "cancelled"
    assert scheduler.priority(RuntimeRequest(torch.ones((1, 8)), 1)) > scheduler.priority(
        RuntimeRequest(torch.ones((1, 1)), 1)
    )


def test_deadline_is_monotonic():
    request = RuntimeRequest([1], 1, deadline=time.monotonic() - 1)
    assert DecodingController(request).check(0) == "deadline"


def test_real_generate_wrapper_and_budget_rejection():
    class Config:
        num_hidden_layers = 2
        num_attention_heads = 2
        hidden_size = 8

    class Model:
        config = Config()

        def parameters(self):
            yield torch.zeros(1, dtype=torch.float32)

        def generate(self, input_ids, **kwargs):
            return input_ids

    model = Model()
    request = RuntimeRequest(torch.ones((1, 3), dtype=torch.long), 2, "real")
    output = AdaptiveRuntime().generate(model, request=request)
    assert output.shape == (1, 3)
    limited = AdaptiveRuntime(RuntimeConfig(cache_budget_bytes=1))
    try:
        limited.generate(model, request=request)
    except MemoryError as error:
        assert "budget rejected" in str(error)
    else:
        raise AssertionError("cache budget should reject the request")


def test_bounded_attribution_percentiles():
    attribution = PerformanceAttributor(limit=2)
    attribution.record(latency_seconds=1.0, tokens=2)
    attribution.record(latency_seconds=2.0, tokens=2)
    attribution.record(latency_seconds=3.0, tokens=2)
    summary = attribution.summary()
    assert summary["count"] == 2
    assert summary["p95_seconds"] == 2.95


def test_real_length_aware_batch_generation_restores_order():
    class Model:
        def generate(self, input_ids, **kwargs):
            return input_ids + 10

    requests = [
        RuntimeRequest(torch.tensor([[1, 2, 3]]), 1, "long"),
        RuntimeRequest(torch.tensor([[4]]), 1, "short"),
    ]
    results = AdaptiveRuntime(RuntimeConfig(max_batch_tokens=8)).generate_batch(
        Model(), requests=requests, pad_token_id=0
    )
    assert results[0].tolist() == [11, 12, 13]
    assert results[1].tolist() == [10, 14]


def test_batch_cost_accounts_for_padding_and_generation_budget():
    requests = [
        RuntimeRequest(torch.ones((1, 4), dtype=torch.long), 4, "a"),
        RuntimeRequest(torch.ones((1, 1), dtype=torch.long), 1, "b"),
    ]
    batches = AdaptiveBatcher(10).make_batches(requests)
    assert [len(batch) for batch in batches] == [1, 1]
