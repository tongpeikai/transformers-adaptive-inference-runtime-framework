# Adaptive Inference Runtime Framework

The framework is an opt-in governance layer around Transformers inference. It does not replace `generate`, native `Cache` implementations, tokenizers, or pipelines.

## Runtime path

`RuntimeRequest` enters `AdaptiveScheduler`, which applies bounded concurrency and an EWMA cost estimate. `AdaptiveBatcher` can group requests by length under a token cap and report padding waste. `CacheBudgetManager` performs a conservative KV estimate before admission. `AdaptiveRuntime.generate` then calls the model's real `generate` method. Cancellation and monotonic deadlines are represented by `DecodingController`; applications may translate its stop reason into a `StoppingCriteria`. `PerformanceAttributor` and `InferenceMemorySupervisor` record bounded observability data.

All seven mechanisms are independently usable and disabled unless an application explicitly constructs the runtime. No GPU kernel is claimed to be forcibly interrupted.
