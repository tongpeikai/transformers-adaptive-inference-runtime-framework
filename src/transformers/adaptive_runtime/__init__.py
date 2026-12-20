"""Opt-in adaptive controls for Transformers inference.

The package deliberately wraps, rather than replaces, ``generate`` and the native
Cache implementations.  Every control is independently configurable.
"""

from .runtime import (
    AdaptiveBatcher,
    AdaptiveRuntime,
    AdaptiveScheduler,
    CacheBudgetManager,
    DecodingController,
    InferenceMemorySupervisor,
    PerformanceAttributor,
    RuntimeConfig,
    RuntimeRequest,
)


__all__ = [
    "AdaptiveBatcher",
    "AdaptiveRuntime",
    "AdaptiveScheduler",
    "CacheBudgetManager",
    "DecodingController",
    "InferenceMemorySupervisor",
    "PerformanceAttributor",
    "RuntimeConfig",
    "RuntimeRequest",
]
