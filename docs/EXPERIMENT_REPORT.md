# Experimental Report

This repository intentionally does not contain fabricated benchmark numbers. Run `python benchmarks/adaptive_runtime_benchmark.py` with a locally available small checkpoint to produce JSON measurements for baseline and runtime paths under the same inputs and generation parameters.

The report must include throughput (tokens/s), P95 latency, TTFT, CPU RSS or CUDA peak allocation, padding ratio, output equality, admission rejection, and cancellation recovery. CPU-only runs are valid; CUDA fields are recorded as unavailable. Results are hardware- and checkpoint-specific and positive speedups are not assumed.

## Recorded run

The reproducible run used `sshleifer/tiny-gpt2`, one prompt (`The adaptive runtime`), eight new tokens, five measured repetitions after one warmup, PyTorch `2.16.0+cpu`, and the local Transformers source tree. The saved raw file is `benchmarks/results/tiny-gpt2-cpu-r5.json`.

| Path | Tokens/s | Output equal to baseline |
|---|---:|---|
| Baseline `generate` | 1025.4 | reference |
| Adaptive runtime | 412.0 | yes |
| Dynamic CPU INT8 + adaptive runtime | 537.6 | yes |

Measured P95 latency was 12.13 ms for baseline, 19.42 ms for the adaptive path, and 24.30 ms for dynamic INT8. RSS snapshots were approximately 360 MB for baseline/adaptive and 388 MB for INT8. With one request, padding ratio is necessarily 0%; the batcher unit tests cover non-zero padding waste.

This remains a short CPU run and is not a statistically robust performance claim. CUDA peak memory was unavailable on the CPU-only host. TTFT and phase-separated tokenization/prefill/decode timings are not claimed by this benchmark because it uses a non-streaming `generate` call; the result explicitly records the limitation rather than substituting total latency for TTFT.

A separate streamer pass is saved in `benchmarks/results/tiny-gpt2-cpu-final.json` and records TTFT directly: 11.87 ms baseline and 6.26 ms adaptive for that pass. These values are not merged with the five-run latency table because they use a different measurement path.

## Real batching comparison

The raw result `benchmarks/results/tiny-gpt2-cpu-batch-final2.json` also contains a two-request comparison using the same checkpoint and eight new tokens. The measured input padding ratio was 35%. Fixed padded batching reached 396.4 tokens/s (40.36 ms), while the length-aware runtime batch reached 884.8 tokens/s (18.08 ms) in this short run. Both paths returned two results; this is a single CPU sample and should not be generalized as a universal speedup.

## Additional checkpoint audit

`distilgpt2` was also evaluated without quantization using four new tokens and one measured run. Its raw result is `benchmarks/results/distilgpt2-cpu-audit.json`: baseline 47.36 tokens/s versus adaptive 43.65 tokens/s, with identical output IDs. This result is intentionally kept separate from the `tiny-gpt2` batch ratio and is not combined into the headline comparison.

## v1.0.1 measurement refresh

The refreshed raw result `benchmarks/results/tiny-gpt2-v1.0.1.json` uses a locally cached `sshleifer/tiny-gpt2` checkpoint, one warmup per path, five alternating baseline/adaptive measurements, and actual generated-token counts. Baseline median latency was 10.19 ms (P95 11.43 ms; 698.7 tokens/s from the final sample), while adaptive median latency was 10.93 ms (P95 11.05 ms; 600.1 tokens/s from the final sample); output IDs were equal. The two-request workload measured 35% padding and triggered adaptive bucket sizes `[1, 1]`; fixed padded batching measured 539.8 tokens/s versus 851.6 tokens/s for the length-bucketed path. These are short CPU measurements and retain the negative single-request result.
