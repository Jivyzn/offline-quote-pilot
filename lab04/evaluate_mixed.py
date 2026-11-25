"""Evaluate supplied-context tasks separately by task and thinking mode."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

from common import ROOT, audit_data, load_rows, prompt_messages, score_final, separate_qwen_final


def summary(rows):
    result = {}
    for name in sorted({row["task"] for row in rows}):
        for thinking in (False, True):
            subset = [row for row in rows if row["task"] == name and row["thinking"] == thinking]
            if not subset:
                continue
            totals = Counter()
            for row in subset:
                for key in ("json_valid", "schema_valid", "task_pass", "answer_correct", "unit_correct"):
                    if key in row["scores"]:
                        totals[key] += bool(row["scores"][key])
            result[name + ("/thinking" if thinking else "/direct")] = {
                "examples": len(subset), "counts": dict(totals),
                "percentages": {key: round(100 * count / len(subset), 2) for key, count in totals.items()},
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--mode", choices=("direct", "thinking", "both"), default="direct")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--limit", type=int, help="Optional execution/protocol check, not the full benchmark.")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1) or (args.max_new_tokens is not None and args.max_new_tokens < 1):
        parser.error("Batch size and optional limits must be positive.")
    audit_data()
    rows = load_rows(ROOT / "data" / f"{args.split}.jsonl")
    rows = [row for row in rows if args.mode == "both" or row["thinking"] == (args.mode == "thinking")]
    if args.limit:
        rows = rows[:args.limit]
    if args.split == "test":
        print("FINAL TEST: reserve this split until training choices are fixed.", flush=True)
    directory = ROOT / "runs" / ("mixed-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    directory.mkdir(parents=True, exist_ok=False)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise SystemExit("Activate the CUDA-enabled project environment.")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map={"": 0})
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    outputs = []
    metadata = {
        "model": args.model, "adapter": str(args.adapter) if args.adapter else None,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "split": args.split, "mode": args.mode, "batch_size": args.batch_size,
        "precision": "float16 unquantized base; no manual GPU memory cap",
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "accelerate")},
        "gpu": torch.cuda.get_device_name(0),
        "dataset_sha256": hashlib.sha256((ROOT / "data" / f"{args.split}.jsonl").read_bytes()).hexdigest(),
        "prompt_sha256": sorted({hashlib.sha256(prompt_messages(row)[0]["content"].encode()).hexdigest() for row in rows}),
        "generation": {"direct": {"do_sample": False, "max_new_tokens": args.max_new_tokens or 256},
                       "thinking": {"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20,
                                    "min_p": 0.0, "seed": 42, "max_new_tokens": args.max_new_tokens or 1024}},
        "scoring_notice": "Raw final JSON only; no repair. Broad task_pass checks schema, answer, unit and source-ID requirements. Explanation correctness is not automatically graded. Contexts are supplied; retrieval is not evaluated.",
    }
    (directory / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Evaluating {len(rows)} mixed cases. Outputs: {directory}", flush=True)
    started = time.perf_counter()
    status = "complete"
    try:
        with (directory / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            # Keep the generation protocol consistent within each batch.
            for thinking in (False, True):
                cases = [row for row in rows if row["thinking"] == thinking]
                torch.manual_seed(42)
                for begin in range(0, len(cases), args.batch_size):
                    batch = cases[begin:begin + args.batch_size]
                    prompts = [tokenizer.apply_chat_template(prompt_messages(row), tokenize=False,
                               add_generation_prompt=True, enable_thinking=thinking) for row in batch]
                    inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
                    generate = {"do_sample": False, "max_new_tokens": args.max_new_tokens or 256}
                    if thinking:
                        generate = {"do_sample": True, "temperature": 0.6, "top_p": 0.95,
                                    "top_k": 20, "min_p": 0.0, "max_new_tokens": args.max_new_tokens or 1024}
                    with torch.inference_mode():
                        tokens = model.generate(**inputs, **generate, pad_token_id=tokenizer.pad_token_id)
                    for row, token_ids in zip(batch, tokens[:, inputs["input_ids"].shape[1]:].tolist()):
                        final = separate_qwen_final(token_ids, tokenizer, thinking)
                        scores = score_final(final["final_answer"], row)
                        record = {"id": row["id"], "group_id": row["group_id"], "task": row["task"],
                                  "thinking": thinking, "enquiry": row["enquiry"], "expected": row["expected"],
                                  **final, "scores": scores}
                        outputs.append(record)
                        stream.write(json.dumps(record) + "\n")
                    stream.flush()
                    passed = sum(record["scores"]["task_pass"] for record in outputs)
                    print(f"{len(outputs)}/{len(rows)} | structured task pass {100 * passed / len(outputs):.1f}%", flush=True)
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception:
        status = "failed"
        raise
    finally:
        torch.cuda.synchronize()
        report = {**metadata, "status": status, "completed_examples": len(outputs),
                  "wall_seconds": round(time.perf_counter() - started, 3), "by_task_and_mode": summary(outputs),
                  "peak_pytorch_tensor_memory_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
        (directory / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("\nFINAL METRICS\n" + json.dumps(report, indent=2))
        print("\nFIRST FIVE FAILURES")
        print(json.dumps([row for row in outputs if not row["scores"]["task_pass"]][:5], indent=2))


if __name__ == "__main__":
    main()
