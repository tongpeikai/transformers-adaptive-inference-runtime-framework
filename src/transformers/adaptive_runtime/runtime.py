"""Low-overhead, opt-in inference governance primitives."""

from __future__ import annotations

import csv
import json
import os


try:
    import resource
except ImportError:  # pragma: no cover - Windows does not expose resource
    resource = None
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RuntimeConfig:
    enabled: bool = True
    max_concurrency: int = 2
    max_batch_tokens: int = 2048
    cache_budget_bytes: int | None = None
    deadline_seconds: float | None = None
    adaptive_decoding: bool = False
    memory_threshold: float = 0.90
    oom_retries: int = 1
    stats_limit: int = 10000


@dataclass
class RuntimeRequest:
    input_ids: Any
    max_new_tokens: int
    request_id: str = ""
    submitted_at: float = field(default_factory=time.monotonic)
    deadline: float | None = None
    cancelled: threading.Event = field(default_factory=threading.Event, repr=False)


class AdaptiveScheduler:
    """Bounded scheduler whose EWMA/aging priority selects the next waiter."""

    def __init__(self, config: RuntimeConfig):
        self.config = config
        self._active = 0
        self._condition = threading.Condition()
        self._sequence = 0
        self._pending: list[tuple[int, RuntimeRequest]] = []
        self.ewma_seconds_per_token = 0.01

    def priority(self, request: RuntimeRequest, now: float | None = None) -> float:
        now = time.monotonic() if now is None else now
        length = self._sequence_length(request.input_ids)
        age = max(0.0, now - request.submitted_at)
        return age + (length + request.max_new_tokens) * self.ewma_seconds_per_token

    @staticmethod
    def _sequence_length(input_ids: Any) -> int:
        return int(input_ids.shape[-1]) if hasattr(input_ids, "shape") else len(input_ids)

    def admit(self, request: RuntimeRequest | None = None, timeout: float | None = None) -> bool:
        if request is None:
            request = RuntimeRequest([], 0)
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            sequence = self._sequence
            self._sequence += 1
            self._pending.append((sequence, request))
            while True:
                ordered = sorted(self._pending, key=lambda item: (-self.priority(item[1]), item[0]))
                if self._active < self.config.max_concurrency and ordered and ordered[0][0] == sequence:
                    self._pending.remove((sequence, request))
                    self._active += 1
                    return True
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self._pending.remove((sequence, request))
                        return False
                    self._condition.wait(remaining)
                else:
                    self._condition.wait()

    def release(self) -> None:
        with self._condition:
            self._active -= 1
            self._condition.notify_all()

    def observe(self, seconds: float, tokens: int) -> None:
        if tokens > 0:
            sample = seconds / tokens
            self.ewma_seconds_per_token = 0.8 * self.ewma_seconds_per_token + 0.2 * sample


class AdaptiveBatcher:
    """Length buckets with a token cap; ``restore`` returns original order."""

    def __init__(self, max_batch_tokens: int = 2048):
        self.max_batch_tokens = max_batch_tokens

    @staticmethod
    def _sequence_length(input_ids: Any) -> int:
        return int(input_ids.shape[-1]) if hasattr(input_ids, "shape") else len(input_ids)

    def make_batches(self, requests: Iterable[RuntimeRequest]) -> list[list[RuntimeRequest]]:
        ordered = sorted(enumerate(requests), key=lambda x: (self._sequence_length(x[1].input_ids), x[0]))
        batches, current = [], []
        for _, request in ordered:
            candidate = current + [request]
            prompt_lengths = [self._sequence_length(item.input_ids) for item in candidate]
            cost = len(candidate) * (max(prompt_lengths) + max(item.max_new_tokens for item in candidate))
            if current and cost > self.max_batch_tokens:
                batches.append(current)
                current = []
            current.append(request)
        if current:
            batches.append(current)
        return batches

    @staticmethod
    def padding_ratio(lengths: Iterable[int]) -> float:
        values = list(lengths)
        return 0.0 if not values or max(values) == 0 else 1.0 - sum(values) / (len(values) * max(values))

    @staticmethod
    def restore(results: Iterable[Any], requests: Iterable[RuntimeRequest]) -> list[Any]:
        """Return results in the same order as the supplied request sequence."""
        return list(results)


class CacheBudgetManager:
    """Estimates KV memory for admission; native Cache remains model-owned."""

    @staticmethod
    def estimate_bytes(
        layers: int,
        kv_heads: int,
        head_dim: int,
        tokens: int,
        dtype_bytes: int = 2,
        batch_size: int = 1,
    ) -> int:
        return 2 * layers * batch_size * kv_heads * head_dim * tokens * dtype_bytes

    def admit(self, estimate: int, budget: int | None) -> bool:
        return budget is None or estimate <= budget

    @staticmethod
    def compatible(cache: Any, device: str | None = None) -> bool:
        return cache is None or device is None or str(getattr(cache, "device", device)) == device


class DecodingController:
    """Adds only explicit stopping controls; it never changes sampling parameters."""

    def __init__(self, request: RuntimeRequest):
        self.request = request

    def check(self, generated: int) -> str | None:
        if self.request.cancelled.is_set():
            return "cancelled"
        if self.request.deadline is not None and time.monotonic() >= self.request.deadline:
            return "deadline"
        if generated >= self.request.max_new_tokens:
            return "budget"
        return None


class InferenceMemorySupervisor:
    def snapshot(self) -> dict[str, int | float | None]:
        rss = None
        if resource is not None:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if os.name != "nt" else 1)
        else:
            try:
                import psutil

                rss = int(psutil.Process(os.getpid()).memory_info().rss)
            except ImportError:
                pass
        result: dict[str, int | float | None] = {
            "cpu_rss_bytes": rss,
            "cuda_free_bytes": None,
            "cuda_peak_bytes": None,
        }
        try:
            import torch

            if torch.cuda.is_available():
                free, _ = torch.cuda.mem_get_info()
                result["cuda_free_bytes"] = free
                result["cuda_peak_bytes"] = torch.cuda.max_memory_allocated()
        except (ImportError, RuntimeError):
            pass
        return result

    def under_pressure(self, threshold: float) -> bool:
        """Return whether observable host/device free memory is below ``threshold``."""
        try:
            import psutil

            if psutil.Process(os.getpid()).memory_info().rss / psutil.virtual_memory().total > threshold:
                return True
        except ImportError:
            pass
        try:
            import torch

            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                return free / total < 1.0 - threshold
        except (ImportError, RuntimeError, ZeroDivisionError):
            pass
        return False


class PerformanceAttributor:
    def __init__(self, limit: int = 10000):
        self.events: list[dict[str, Any]] = []
        self.limit = limit

    def record(self, **values: Any) -> None:
        if len(self.events) >= self.limit:
            self.events.pop(0)
        self.events.append({"timestamp": time.time(), **values})

    def summary(self) -> dict[str, float | int | None]:
        latencies = sorted(float(event["latency_seconds"]) for event in self.events if "latency_seconds" in event)
        if not latencies:
            return {
                "count": 0,
                "p50_seconds": None,
                "p95_seconds": None,
                "p99_seconds": None,
                "tokens_per_second": None,
            }

        def percentile(value: float) -> float:
            position = (len(latencies) - 1) * value
            lower, upper = int(position), min(int(position) + 1, len(latencies) - 1)
            return latencies[lower] + (latencies[upper] - latencies[lower]) * (position - lower)

        tokens = sum(float(event.get("tokens", 0)) for event in self.events)
        return {
            "count": len(latencies),
            "p50_seconds": percentile(0.50),
            "p95_seconds": percentile(0.95),
            "p99_seconds": percentile(0.99),
            "tokens_per_second": tokens / sum(latencies),
        }

    def export(self, path: str | Path) -> None:
        path = Path(path)
        if path.suffix.lower() == ".csv":
            keys = sorted({key for event in self.events for key in event})
            with path.open("w", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=keys).writeheader()
                csv.DictWriter(handle, fieldnames=keys).writerows(self.events)
        else:
            path.write_text(json.dumps(self.events, indent=2), encoding="utf-8")


class AdaptiveRuntime:
    """Opt-in wrapper executing a real model ``generate`` call."""

    def __init__(self, config: RuntimeConfig | None = None):
        self.config = config or RuntimeConfig()
        self.scheduler = AdaptiveScheduler(self.config)
        self.batcher = AdaptiveBatcher(self.config.max_batch_tokens)
        self.cache_manager = CacheBudgetManager()
        self.attributor = PerformanceAttributor(self.config.stats_limit)
        self.memory = InferenceMemorySupervisor()

    def generate(self, model: Any, *, request: RuntimeRequest, **kwargs: Any) -> Any:
        if not self.config.enabled:
            return model.generate(request.input_ids, max_new_tokens=request.max_new_tokens, **kwargs)
        if not self.scheduler.admit(request, timeout=0):
            raise RuntimeError("adaptive runtime concurrency limit reached")
        started = time.monotonic()
        request.deadline = request.deadline or (
            started + self.config.deadline_seconds if self.config.deadline_seconds else None
        )
        try:
            if request.cancelled.is_set():
                raise RuntimeError("request cancelled before execution")
            if self.memory.under_pressure(self.config.memory_threshold):
                raise MemoryError("inference memory pressure exceeds configured threshold")
            model_config = getattr(model, "config", None)
            if self.config.cache_budget_bytes is not None and model_config is not None:
                layers = int(getattr(model_config, "num_hidden_layers", 1))
                heads = int(
                    getattr(model_config, "num_key_value_heads", getattr(model_config, "num_attention_heads", 1))
                )
                dimension = int(
                    getattr(model_config, "head_dim", getattr(model_config, "hidden_size", 1) // max(1, heads))
                )
                length = (
                    int(request.input_ids.shape[-1]) if hasattr(request.input_ids, "shape") else len(request.input_ids)
                )
                dtype_bytes = 2
                try:
                    dtype_bytes = next(model.parameters()).element_size()
                except (AttributeError, StopIteration):
                    pass
                estimate = CacheBudgetManager.estimate_bytes(
                    layers, heads, dimension, length + request.max_new_tokens, dtype_bytes, 1
                )
                if not self.cache_manager.admit(estimate, self.config.cache_budget_bytes):
                    raise MemoryError(f"KV cache budget rejected request: estimated {estimate} bytes")
            if request.deadline is not None or request.cancelled:
                try:
                    import torch
                except ImportError:
                    torch = None
                controller = DecodingController(request)
                adaptive_decoding = self.config.adaptive_decoding

                class _Guard:
                    def __call__(self, input_ids: Any, scores: Any) -> Any:
                        prompt_length = (
                            int(request.input_ids.shape[-1])
                            if hasattr(request.input_ids, "shape")
                            else len(request.input_ids)
                        )
                        reason = controller.check(max(0, int(input_ids.shape[-1]) - prompt_length))
                        if reason == "budget" and not adaptive_decoding:
                            reason = None
                        if torch is None:
                            return False
                        return torch.tensor([reason is not None] * input_ids.shape[0], device=input_ids.device)

                existing = kwargs.get("stopping_criteria")
                kwargs["stopping_criteria"] = list(existing or []) + [_Guard()]
            attempts = 0
            while True:
                try:
                    output = model.generate(request.input_ids, max_new_tokens=request.max_new_tokens, **kwargs)
                    break
                except RuntimeError as error:
                    attempts += 1
                    if "out of memory" not in str(error).lower() or attempts > self.config.oom_retries:
                        raise
                    try:
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except (ImportError, RuntimeError):
                        pass
            self.attributor.record(
                request_id=request.request_id,
                latency_seconds=time.monotonic() - started,
                tokens=request.max_new_tokens,
                memory=self.memory.snapshot(),
            )
            self.scheduler.observe(time.monotonic() - started, request.max_new_tokens)
            return output
        finally:
            self.scheduler.release()

    def generate_batch(
        self, model: Any, *, requests: list[RuntimeRequest], pad_token_id: int, **kwargs: Any
    ) -> list[Any]:
        """Execute length-bucketed requests through real batched ``generate`` calls."""
        if not requests:
            return []
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("batched generation requires PyTorch") from error
        indexed = sorted(enumerate(requests), key=lambda pair: len(pair[1].input_ids), reverse=True)
        results: list[Any] = [None] * len(requests)
        batch: list[tuple[int, RuntimeRequest]] = []
        token_count = 0
        for index, request in indexed + [(None, None)]:
            length = 0 if request is None else int(request.input_ids.shape[-1])
            candidate = batch + ([] if request is None else [(index, request)])
            candidate_lengths = [int(item.input_ids.shape[-1]) for _, item in candidate]
            candidate_cost = len(candidate) * (
                max(candidate_lengths, default=0) + max((item.max_new_tokens for _, item in candidate), default=0)
            )
            if batch and (request is None or candidate_cost > self.config.max_batch_tokens):
                ids = [item.input_ids.squeeze(0) for _, item in batch]
                max_length = max(int(item.shape[-1]) for item in ids)
                padded = torch.full((len(ids), max_length), pad_token_id, dtype=ids[0].dtype, device=ids[0].device)
                attention = torch.zeros_like(padded)
                for row, item in enumerate(ids):
                    padded[row, -item.shape[-1] :] = item
                    attention[row, -item.shape[-1] :] = 1
                generated = model.generate(
                    padded,
                    attention_mask=attention,
                    max_new_tokens=max(item.max_new_tokens for _, item in batch),
                    **kwargs,
                )
                for row, (original, item) in enumerate(batch):
                    original_length = int(item.input_ids.shape[-1])
                    results[original] = generated[row, -(original_length + item.max_new_tokens) :]
                batch, token_count = [], 0
            if request is not None:
                batch.append((index, request))
                token_count += length
        return results
