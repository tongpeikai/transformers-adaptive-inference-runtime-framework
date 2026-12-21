"""Small reproducible benchmark; requires a locally cached small causal LM."""

import argparse
import copy
import json
import threading
import time
from pathlib import Path

import torch

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.adaptive_runtime import AdaptiveBatcher, AdaptiveRuntime, RuntimeConfig, RuntimeRequest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="local or small Hub checkpoint")
    parser.add_argument("--prompt", default="The adaptive runtime")
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--quantized", action="store_true", help="also run real CPU dynamic int8 quantization")
    parser.add_argument("--runs", type=int, default=5, help="measured repetitions after one warmup")
    parser.add_argument("--output", default="benchmarks/results/adaptive_runtime.json")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # tiny-gpt2 uses a legacy PyTorch checkpoint; the checkpoint is explicitly
    # user-selected and trusted for this reproducibility run.
    model = AutoModelForCausalLM.from_pretrained(args.model, weights_only=False, use_kernels=False).eval()
    inputs = tokenizer(args.prompt, return_tensors="pt")
    request = RuntimeRequest(inputs.input_ids, args.new_tokens, "benchmark")

    def run(runtime=None, target_model=model):
        start = time.perf_counter()
        with torch.inference_mode():
            output = (
                runtime.generate(target_model, request=request, attention_mask=inputs.attention_mask)
                if runtime
                else target_model.generate(
                    inputs.input_ids, attention_mask=inputs.attention_mask, max_new_tokens=args.new_tokens
                )
            )
        elapsed = time.perf_counter() - start
        return {
            "elapsed_seconds": elapsed,
            "tokens": int(output.shape[-1] - inputs.input_ids.shape[-1]),
            "tokens_per_second": int(output.shape[-1] - inputs.input_ids.shape[-1]) / elapsed,
            "output_ids": output.tolist(),
        }

    def summarize(samples):
        latencies = sorted(sample["elapsed_seconds"] for sample in samples)

        def index(fraction):
            return latencies[min(len(latencies) - 1, int((len(latencies) - 1) * fraction))]

        result = samples[-1]
        result["runs"] = len(samples)
        result["latency_seconds"] = samples and latencies
        result["p50_seconds"] = index(0.50)
        result["p95_seconds"] = index(0.95)
        result["p99_seconds"] = index(0.99)
        result["rss_bytes"] = __import__("psutil").Process().memory_info().rss
        result["padding_ratio"] = 0.0
        return result

    def measure_pair():
        run(None)
        run(runtime)
        baseline_samples, adaptive_samples = [], []
        for index in range(args.runs):
            if index % 2 == 0:
                baseline_samples.append(run(None))
                adaptive_samples.append(run(runtime))
            else:
                adaptive_samples.append(run(runtime))
                baseline_samples.append(run(None))
        return summarize(baseline_samples), summarize(adaptive_samples)

    def measure_ttft(runtime=None, target_model=model):
        from transformers import TextIteratorStreamer

        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        started = time.perf_counter()

        def generate():
            with torch.inference_mode():
                if runtime:
                    runtime.generate(
                        target_model, request=request, attention_mask=inputs.attention_mask, streamer=streamer
                    )
                else:
                    target_model.generate(
                        inputs.input_ids,
                        attention_mask=inputs.attention_mask,
                        max_new_tokens=args.new_tokens,
                        streamer=streamer,
                    )

        worker = threading.Thread(target=generate)
        worker.start()
        for chunk in streamer:
            if chunk:
                break
        ttft = time.perf_counter() - started
        worker.join()
        return ttft

    runtime = AdaptiveRuntime(RuntimeConfig())
    baseline, optimized = measure_pair()
    baseline["ttft_seconds"] = measure_ttft()
    optimized["ttft_seconds"] = measure_ttft(runtime)
    result = {
        "model": args.model,
        "prompt": args.prompt,
        "new_tokens": args.new_tokens,
        "baseline": baseline,
        "adaptive_runtime": optimized,
        "output_equal": baseline["output_ids"] == optimized["output_ids"],
        "events": runtime.attributor.events,
    }

    # Real fixed-batch versus length-aware batch comparison. Both paths use the
    # same padded inputs and generation settings; only request grouping differs.
    batch_prompts = [args.prompt, f"{args.prompt} with a longer context for batching"]
    batch_inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True)
    lengths = [int(mask.sum()) for mask in batch_inputs.attention_mask]
    padding_ratio = AdaptiveBatcher.padding_ratio(lengths)
    batch_start = time.perf_counter()
    with torch.inference_mode():
        fixed_batch_output = model.generate(
            batch_inputs.input_ids,
            attention_mask=batch_inputs.attention_mask,
            max_new_tokens=args.new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )
    fixed_elapsed = time.perf_counter() - batch_start
    batch_requests = [
        RuntimeRequest(batch_inputs.input_ids[i : i + 1, -lengths[i] :], args.new_tokens, f"batch-{i}")
        for i in range(len(lengths))
    ]
    batch_runtime = AdaptiveRuntime(RuntimeConfig(max_batch_tokens=20))
    adaptive_bucket_sizes = [len(batch) for batch in batch_runtime.batcher.make_batches(batch_requests)]
    adaptive_batch_start = time.perf_counter()
    with torch.inference_mode():
        adaptive_batch_output = batch_runtime.generate_batch(
            model, requests=batch_requests, pad_token_id=tokenizer.pad_token_id
        )
    adaptive_batch_elapsed = time.perf_counter() - adaptive_batch_start
    result["batch_comparison"] = {
        "request_count": len(batch_requests),
        "input_lengths": lengths,
        "padding_ratio": padding_ratio,
        "fixed_batch_seconds": fixed_elapsed,
        "fixed_batch_tokens_per_second": len(batch_requests) * args.new_tokens / fixed_elapsed,
        "adaptive_batch_seconds": adaptive_batch_elapsed,
        "adaptive_batch_tokens_per_second": len(batch_requests) * args.new_tokens / adaptive_batch_elapsed,
        "adaptive_bucket_sizes": adaptive_bucket_sizes,
        "result_count": len(adaptive_batch_output),
        "fixed_output_shape": list(fixed_batch_output.shape),
        "adaptive_output_shapes": [list(output.shape) for output in adaptive_batch_output],
    }
    if args.quantized:
        quantized_model = torch.quantization.quantize_dynamic(
            copy.deepcopy(model), {torch.nn.Linear}, dtype=torch.qint8
        ).eval()
        quant_runtime = AdaptiveRuntime(RuntimeConfig())
        quantized_samples = [run(quant_runtime, quantized_model) for _ in range(args.runs)]
        result["quantized_adaptive_runtime"] = summarize(quantized_samples)
        result["quantized_events"] = quant_runtime.attributor.events
        result["quantized_output_equal_to_baseline"] = (
            baseline["output_ids"] == result["quantized_adaptive_runtime"]["output_ids"]
        )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
