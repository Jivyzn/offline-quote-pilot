"""Evaluate base Qwen, a LoRA adapter, or a merged model on identical cases."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

from prepare_data import audit_dataset
from task import FIELDS, SYSTEM_PROMPT, messages_for, score_response

ROOT = Path(__file__).resolve().parent


def package_versions():
    versions = {}
    for name in ("torch", "transformers", "peft", "accelerate"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def read_cases(filename, limit):
    cases = []
    with filename.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                cases.append(json.loads(line))
                if limit is not None and len(cases) >= limit:
                    break
    return cases


def summarize(records, generation_seconds, wall_seconds, metadata):
    count = len(records)
    denominator = max(count, 1)
    totals = Counter()
    fields = Counter()
    for record in records:
        scores = record["scores"]
        for name in ("json_valid", "schema_valid", "exact_match"):
            totals[name] += bool(scores[name])
        for name in FIELDS:
            fields[name] += bool(scores["field_correct"][name])
    return {
        **metadata,
        "completed_examples": count,
        "correct_counts": dict(totals),
        "percentages": {name: round(100 * totals[name] / denominator, 2) for name in ("json_valid", "schema_valid", "exact_match")},
        "field_accuracy_percent": {name: round(100 * fields[name] / denominator, 2) for name in FIELDS},
        "generation_seconds": round(generation_seconds, 3),
        "wall_seconds": round(wall_seconds, 3),
        "generation_examples_per_second": round(count / generation_seconds, 3) if generation_seconds else 0,
        "scoring_notice": "Strict raw JSON; no fence removal or repair. Field denominators include every case. Missing-detail array order is ignored.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B", help="A Hub ID or local model directory.")
    parser.add_argument("--adapter", type=Path, help="Optional trained LoRA adapter to evaluate.")
    parser.add_argument("--offline", action="store_true", help="Load only local/cached model files.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--limit", type=int, help="Optional example count for a quick execution check.")
    parser.add_argument("--output-dir", type=Path, help="New directory for predictions and metrics.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size, token count and optional example limit must be positive.")

    wall_start = time.perf_counter()
    audit_dataset(args.data_dir)
    data_file = args.data_dir / f"{args.split}.jsonl"
    cases = read_cases(data_file, args.limit)
    if not cases:
        parser.error("The selected dataset has no examples.")
    if args.split == "test":
        print("FINAL TEST SPLIT: do not tune prompts or training settings using its individual answers.", flush=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    label = "adapter" if args.adapter else "base"
    output_dir = args.output_dir or ROOT / "runs" / f"{label}-{args.split}-{timestamp}"
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error("Output directory is not empty; use a new run directory.")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise SystemExit("Activate the existing .venv containing torch and transformers.") from error
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Activate the GPU environment that passed your earlier check.")

    print(f"Evaluating {len(cases)} {args.split} enquiries; batch size {args.batch_size}.", flush=True)
    print("Loading unquantized 16-bit Qwen. No manual GPU memory cap is configured.", flush=True)
    print("Outputs:", output_dir, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.offline)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float16,
        device_map={"": 0},
        local_files_only=args.offline,
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
    model.eval()

    metadata = {
        "run_started_utc": timestamp,
        "model": args.model,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "adapter": str(args.adapter) if args.adapter else None,
        "precision": "float16, unquantized base",
        "split": args.split,
        "planned_examples": len(cases),
        "dataset_sha256": hashlib.sha256(data_file.read_bytes()).hexdigest(),
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "package_versions": package_versions(),
        "gpu": torch.cuda.get_device_name(0),
        "pytorch_cuda_runtime": torch.version.cuda,
        "generation": {"do_sample": False, "enable_thinking": False, "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size},
        "data_notice": "Synthetic extraction exercises; no RAG sources are supplied in this task.",
    }
    (output_dir / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    predictions = []
    generation_seconds = 0.0
    interrupted = False
    try:
        with (output_dir / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            for start in range(0, len(cases), args.batch_size):
                batch = cases[start:start + args.batch_size]
                # Only the customer enquiry enters generation; gold answers stay out.
                prompts = [
                    tokenizer.apply_chat_template(
                        messages_for(row["enquiry"]),
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    ) for row in batch
                ]
                inputs = tokenizer(
                    prompts,
                    padding=True,
                    add_special_tokens=False,
                    return_tensors="pt",
                ).to("cuda")
                torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(
                        **inputs,
                        do_sample=False,
                        max_new_tokens=args.max_new_tokens,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                generation_seconds += elapsed
                new_tokens = generated[:, inputs["input_ids"].shape[1]:]
                responses = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                for row, response in zip(batch, responses):
                    record = {
                        "id": row["id"],
                        "group_id": row["group_id"],
                        "enquiry": row["enquiry"],
                        "expected": row["expected"],
                        "response": response.strip(),
                        "scores": score_response(response, row["expected"]),
                        "amortized_generation_seconds": round(elapsed / len(batch), 6),
                    }
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    predictions.append(record)
                stream.flush()
                del inputs, generated, new_tokens
                metrics = summarize(predictions, generation_seconds, time.perf_counter() - wall_start, metadata)
                metrics["status"] = "running"
                (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
                if len(predictions) == len(cases) or start // args.batch_size % 5 == 0:
                    print(
                        f"{len(predictions)}/{len(cases)} | "
                        f"raw JSON {metrics['percentages']['json_valid']:.1f}% | "
                        f"schema {metrics['percentages']['schema_valid']:.1f}% | "
                        f"exact {metrics['percentages']['exact_match']:.1f}% | "
                        f"generation {metrics['generation_examples_per_second']:.2f} cases/s",
                        flush=True,
                    )
    except KeyboardInterrupt:
        interrupted = True
        print("\nStopped; completed predictions and partial metrics are retained.", flush=True)
    except torch.OutOfMemoryError:
        print("\nGPU allocation failed. Completed predictions remain saved.")
        print("Retry in a new output directory with a smaller --batch-size; precision remains 16-bit.")
        raise

    metrics = summarize(predictions, generation_seconds, time.perf_counter() - wall_start, metadata)
    metrics["status"] = "interrupted" if interrupted else "complete"
    metrics["peak_pytorch_tensor_memory_mib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\nFINAL METRICS" if not interrupted else "\nPARTIAL METRICS")
    print(json.dumps(metrics, indent=2))
    print("\nFIRST THREE FAILURES")
    for record in [row for row in predictions if not row["scores"]["exact_match"]][:3]:
        print(json.dumps({key: record[key] for key in ("id", "enquiry", "expected", "response")}, indent=2))


if __name__ == "__main__":
    main()
