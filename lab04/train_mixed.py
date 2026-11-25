"""A separate mixed-task LoRA pilot; starts fresh from the same unquantized base."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import time

from common import build_training_example, audit_data, score_final, EXTRACTION_PROMPT, REASONING_PROMPT

ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def load_training_rows(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("The training split is empty.")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate training IDs.")
    for row in rows:
        if not row["id"].startswith("train-"):
            raise ValueError("This pilot accepts the training split only; do not train on validation or test.")
        if not score_final(json.dumps(row["expected"]), row)["task_pass"]:
            raise ValueError(f"Invalid training target: {row['id']}")
    return rows


def pad_examples(examples, pad_id):
    """Pure Python collator: right-pad inputs, mask prompt and padding in labels."""
    width = max(len(example["input_ids"]) for example in examples)
    return {
        "input_ids": [row["input_ids"] + [pad_id] * (width - len(row["input_ids"])) for row in examples],
        "attention_mask": [[1] * len(row["input_ids"]) + [0] * (width - len(row["input_ids"])) for row in examples],
        "labels": [row["labels"] + [-100] * (width - len(row["labels"])) for row in examples],
        "case_ids": [row["case_id"] for row in examples],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--output-dir", type=Path, help="Required for training. Use a new directory; existing directories are never overwritten.")
    parser.add_argument("--check-data", action="store_true", help="Tokenize and validate all training examples without loading model weights or requiring CUDA.")
    parser.add_argument("--max-steps", type=int, default=300, help="Successful optimizer updates; this is a pilot, not full training.")
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.max_steps, args.micro_batch_size, args.gradient_accumulation, args.rank, args.alpha) < 1 or not (0 < args.learning_rate < 1):
        parser.error("Counts and LoRA dimensions must be positive; learning rate must be between 0 and 1.")
    if not args.check_data and args.output_dir is None:
        parser.error("Training requires --output-dir; use --check-data for tokenization checks only.")
    if not args.check_data and args.output_dir.exists():
        parser.error("Choose a new output directory; this pilot does not resume optimizer state.")
    data_path = ROOT / "data" / "train.jsonl"
    audit_data(ROOT / "data")
    rows = load_training_rows(data_path)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must supply an EOS token.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    examples = [build_training_example(tokenizer, row) for row in rows]
    maximum_length = max(len(row["input_ids"]) for row in examples)
    print("TOKENIZATION CHECK\n" + json.dumps({
        "status": "passed", "examples_checked": len(examples),
        "input_ids": "nonempty flat lists of nonnegative integers",
        "minimum_prompt_tokens": min(row["prompt_tokens"] for row in examples),
        "maximum_prompt_tokens": max(row["prompt_tokens"] for row in examples),
        "longest_sequence_tokens": maximum_length,
        "loss_labels": "prompt masked; assistant completion and EOS supervised, including worked solutions in thinking mode",
    }, indent=2), flush=True)
    if args.check_data:
        return

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise SystemExit("Activate your CUDA-enabled project environment.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    # Both choices use 16-bit base weights. BF16 has a wider exponent range.
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    print(f"Loading unquantized {dtype} base weights. No manual GPU memory cap.", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map={"": 0})
    if maximum_length > model.config.max_position_embeddings:
        raise ValueError("A training example exceeds the model context. No example was silently truncated.")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=args.rank, lora_alpha=args.alpha,
        lora_dropout=0.05, target_modules=["q_proj", "v_proj"], bias="none",
    ))
    # Use FP32 adapter parameters/optimizer state even when the frozen base is 16-bit.
    trainable = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if "lora_" not in name:
                raise RuntimeError(f"Unexpected trainable base parameter: {name}")
            parameter.data = parameter.data.float()
            trainable.append((name, parameter))
    if not trainable:
        raise RuntimeError("No LoRA parameters were attached.")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    model.print_trainable_parameters()
    parameters = [parameter for _, parameter in trainable]
    before = {name: parameter.detach().cpu().clone() for name, parameter in trainable}
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
    rng = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(
        examples, batch_size=args.micro_batch_size, shuffle=True, generator=rng,
        num_workers=0, collate_fn=lambda batch: pad_examples(batch, tokenizer.pad_token_id),
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    settings = {
        "model": args.model, "model_revision": getattr(model.config, "_commit_hash", None),
        "base_precision": str(dtype), "adapter_precision": "torch.float32",
        "quantization": None, "manual_gpu_memory_cap": None,
        "gpu": torch.cuda.get_device_name(0), "seed": args.seed,
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "accelerate")},
        "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "system_prompt_sha256": {"extraction": hashlib.sha256(EXTRACTION_PROMPT.encode()).hexdigest(), "reasoning": hashlib.sha256(REASONING_PROMPT.encode()).hexdigest()},
        "available_training_examples": len(examples), "max_sequence_tokens_observed": maximum_length,
        "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "max_steps": args.max_steps, "micro_batch_size": args.micro_batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "learning_rate": args.learning_rate, "warmup_steps": min(10, args.max_steps),
        "lora_rank": args.rank, "lora_alpha": args.alpha, "lora_dropout": 0.05,
        "target_modules": ["q_proj", "v_proj"],
        "training_mode": "mixed extraction, arithmetic, constraints and unknown answers; direct and thinking completions",
        "fresh_adapter": True,
        "available_examples_by_task": dict(Counter(row["task"] for row in rows)),
        "loss_weighting": "Mean cross entropy over supervised tokens across each accumulation window.",
        "checkpoint_notice": "Adapter/tokenizer only. Optimizer and RNG state are not resumable checkpoints.",
    }
    write_json(args.output_dir / "training_config.json", settings)
    print(f"{len(examples)} examples available; pilot target {args.max_steps} updates; longest sequence {maximum_length} tokens.", flush=True)
    print("Training loss covers assistant completions only. Thinking targets include a short worked solution.", flush=True)
    print("Outputs:", args.output_dir.resolve(), flush=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    iterator = iter(loader)
    completed = 0
    attempts = 0
    examples_seen = 0
    distinct_ids = set()
    tasks_seen = Counter()
    thinking_seen = 0
    row_lookup = {row["id"]: row for row in rows}
    skipped_overflows = 0
    consecutive_overflows = 0
    status = "running"
    losses = []
    failure = None

    def save_adapter(directory):
        directory.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(directory, safe_serialization=True)
        tokenizer.save_pretrained(directory)

    try:
        while completed < args.max_steps:
            window = []
            for _ in range(args.gradient_accumulation):
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    batch = next(iterator)
                window.append(batch)
            # Causal LM shifts labels left once; exclude label index zero in the count.
            token_counts = [sum(value != -100 for row in batch["labels"] for value in row[1:]) for batch in window]
            total_tokens = sum(token_counts)
            if not total_tokens:
                raise RuntimeError("No supervised tokens in this optimizer update.")
            optimizer.zero_grad(set_to_none=True)
            lr = args.learning_rate * min(1.0, (completed + 1) / settings["warmup_steps"])
            for group in optimizer.param_groups:
                group["lr"] = lr
            window_loss = 0.0
            for batch, count in zip(window, token_counts):
                ids = batch.pop("case_ids")
                examples_seen += len(ids)
                distinct_ids.update(ids)
                tasks_seen.update(row_lookup[case_id]["task"] for case_id in ids)
                thinking_seen += sum(row_lookup[case_id]["thinking"] for case_id in ids)
                tensors = {key: torch.tensor(value, dtype=torch.long, device="cuda") for key, value in batch.items()}
                with torch.autocast(device_type="cuda", dtype=dtype):
                    output = model(**tensors)
                    loss = output.loss * (count / total_tokens)
                if not torch.isfinite(loss.detach()).item():
                    raise FloatingPointError("Non-finite loss. No invalid optimizer update will be applied.")
                window_loss += loss.detach().float().item()
                scaler.scale(loss).backward()
                del output, tensors, loss
            attempts += 1
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            finite_grad = torch.isfinite(grad_norm).item()
            if not finite_grad and not scaler.is_enabled():
                raise FloatingPointError("Non-finite BF16 gradients. Pilot stopped before the update.")
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.is_enabled() and scaler.get_scale() < old_scale:
                skipped_overflows += 1
                consecutive_overflows += 1
                print("FP16 gradient overflow: skipped update; reduced loss scale.", flush=True)
                if consecutive_overflows >= 10:
                    raise FloatingPointError("Ten consecutive gradient overflows. Stop and inspect before continuing.")
                continue
            consecutive_overflows = 0
            completed += 1
            losses.append(window_loss)
            entry = {
                "step": completed, "target_steps": args.max_steps,
                "training_loss": round(window_loss, 6), "gradient_norm_before_clipping": round(grad_norm.item(), 6),
                "learning_rate": lr, "examples_seen": examples_seen,
                "distinct_examples_seen": len(distinct_ids),
                "examples_by_task": dict(tasks_seen), "thinking_examples_seen": thinking_seen,
                "peak_pytorch_tensor_memory_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            }
            with (args.output_dir / "training_log.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry) + "\n")
            if completed == 1 or completed % 5 == 0:
                print(json.dumps(entry), flush=True)
            if completed % 100 == 0 and completed < args.max_steps:
                save_adapter(args.output_dir / f"step-{completed:06d}")
        status = "complete"
    except KeyboardInterrupt:
        status = "interrupted"
        print("Interrupted; saving the adapter from completed updates.", flush=True)
    except Exception as error:
        status = "failed"
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        optimizer.zero_grad(set_to_none=True)
        save_adapter(args.output_dir / "adapter")
        changes = {name: float((parameter.detach().cpu() - before[name]).abs().max()) for name, parameter in trainable}
        summary = {
            "finished_utc": datetime.now(timezone.utc).isoformat(), "status": status,
            "error": failure, "completed_optimizer_updates": completed, "attempted_optimizer_updates": attempts,
            "examples_seen": examples_seen, "distinct_examples_seen": len(distinct_ids),
                "examples_by_task": dict(tasks_seen), "thinking_examples_seen": thinking_seen,
            "skipped_fp16_overflows": skipped_overflows,
            "first_training_loss": losses[0] if losses else None,
            "last_training_loss": losses[-1] if losses else None,
            "adapter_tensors_changed": sum(value > 0 for value in changes.values()),
            "adapter_tensors_total": len(changes), "largest_adapter_parameter_change": max(changes.values()),
            "seconds": round(time.perf_counter() - started, 3),
            "peak_pytorch_tensor_memory_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "notice": "Training loss is not validation accuracy. This synthetic mixed pilot does not establish general reasoning ability or real-world reliability.",
        }
        write_json(args.output_dir / "training_summary.json", summary)
        print("\nTRAINING SUMMARY\n" + json.dumps(summary, indent=2), flush=True)
        print("Adapter:", (args.output_dir / "adapter").resolve(), flush=True)


if __name__ == "__main__":
    main()
