"""Continue the Lab 07 LoRA with a wall-clock deadline and timed checkpoints."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import random
import time

from long_run_data import build_cases
from indexed_plan import SYSTEM_PROMPT, mark_question, messages_for


def training_example(tokenizer, case):
    from lab03_utils import require_token_ids
    encoded = tokenizer.apply_chat_template(
        messages_for(mark_question(case.question)), tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_dict=True,
    )
    prefix = require_token_ids(encoded["input_ids"], "prompt input_ids")
    target = json.dumps(case.target, separators=(",", ":"))
    completion = require_token_ids(tokenizer.encode(target, add_special_tokens=False), "target input_ids")
    completion = completion + [tokenizer.eos_token_id]
    return {"input_ids": prefix + completion, "labels": [-100] * len(prefix) + completion,
            "case_id": case.id, "prompt_tokens": len(prefix), "answer_tokens": len(completion)}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--start-adapter", type=Path,
                        default=Path(__file__).resolve().parents[1] / "lab07/outputs/role-balanced/adapter")
    parser.add_argument("--minutes", type=float, default=120.0,
                        help="Training time after loading the model. Save and exit between updates.")
    parser.add_argument("--checkpoint-minutes", type=float, default=20.0)
    parser.add_argument("--check-data", action="store_true", help="Check the dataset and tokenizer on CPU.")
    parser.add_argument("--max-updates", type=int, help="Optional earlier stop after this many successful updates.")
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.micro_batch_size, args.gradient_accumulation) < 1 or not (0 < args.learning_rate < 1):
        parser.error("Batch and accumulation must be positive, with 0 < learning rate < 1.")
    if args.max_updates is not None and args.max_updates < 1:
        parser.error("--max-updates must be positive.")
    if not args.check_data and (args.output_dir is None or args.output_dir.exists()):
        parser.error("Set --output-dir to a new directory. Existing runs are preserved.")

    if not all(math.isfinite(t) and t > 0 for t in (args.minutes, args.checkpoint_minutes)):
        parser.error("Training and checkpoint times must be positive and finite.")
    if not args.check_data and not (args.start_adapter / "adapter_config.json").is_file():
        parser.error(f"Starting adapter not found: {args.start_adapter}")

    cases, source, dataset_hash, _ = build_cases("train")
    # Reuse the tested Lab 04 CPU collator and Qwen token-list validation.
    from train_mixed import pad_examples
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if type(tokenizer.eos_token_id) is not int or tokenizer.eos_token_id < 0:
        raise ValueError("Expected a numeric Qwen EOS token ID.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples = [training_example(tokenizer, case) for case in cases]
    max_tokens = max(len(example["input_ids"]) for example in examples)
    print("TOKENIZATION CHECK\n" + json.dumps({
        "status": "passed", "examples_checked": len(examples),
        "by_target_operation": dict(Counter(case.target["op"] or "abstain" for case in cases)),
        "dataset_sha256": dataset_hash, "longest_sequence_tokens": max_tokens,
        "loss_labels": "prompt and padding masked; JSON selection and EOS supervised",
    }, indent=2), flush=True)
    if args.check_data:
        return

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    if not torch.cuda.is_available():
        raise SystemExit("Use the CUDA-enabled WSL virtual environment.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Loading cached, unquantized {dtype} base weights.", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, device_map={"": 0}, local_files_only=True,
    )
    if max_tokens > model.config.max_position_embeddings:
        raise ValueError("A training example exceeds the model context.")
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, str(args.start_adapter), is_trainable=True)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable or any("lora_" not in name for name, p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("Only LoRA weights may be trainable.")
    for parameter in trainable:
        parameter.data = parameter.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    model.print_trainable_parameters()
    initial = [parameter.detach().cpu().clone() for parameter in trainable]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    loader = torch.utils.data.DataLoader(
        examples, batch_size=args.micro_batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed), num_workers=0,
        collate_fn=lambda rows: pad_examples(rows, tokenizer.pad_token_id),
    )
    target = args.max_updates
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    settings = {
        "model": args.model, "model_revision": getattr(model.config, "_commit_hash", None),
        "base_precision": str(dtype), "adapter_precision": "torch.float32", "quantization": None,
        "manual_gpu_memory_cap": None, "seed": args.seed, "examples_available": len(examples),
        "source_train_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "indexed_train_sha256": dataset_hash, "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "target_updates": target, "max_micro_batches_per_update": args.gradient_accumulation,
        "micro_batch_size": args.micro_batch_size, "learning_rate": args.learning_rate,
        "start_adapter": str(args.start_adapter.resolve()), "minutes": args.minutes,
        "checkpoint_minutes": args.checkpoint_minutes,
        "notice": "Warm start from saved LoRA weights. New optimizer and training log.",
    }
    write_json(out / "training_config.json", settings)
    print(f"Training for up to {args.minutes:g} minutes from {len(examples)} examples. Output: {out}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    deadline = start + args.minutes * 60
    checkpoint_time = start + args.checkpoint_minutes * 60
    batches = iter(loader)
    completed = attempted = skipped = seen = 0
    loss_values = []
    status = "running"
    failure = None

    def save_adapter(path):
        temporary = path.with_name(path.name + ".saving")
        model.save_pretrained(temporary, safe_serialization=True)
        tokenizer.save_pretrained(temporary)
        temporary.rename(path)

    try:
        with (out / "training_log.jsonl").open("w", encoding="utf-8") as log:
            while time.perf_counter() < deadline and (target is None or completed < target):
                window = list(islice(batches, args.gradient_accumulation))
                if not window:
                    batches = iter(loader)  # Generator shuffles a new pass through the data.
                    window = list(islice(batches, args.gradient_accumulation))
                token_counts = [sum(value != -100 for labels in batch["labels"] for value in labels[1:])
                                for batch in window]
                supervised = sum(token_counts)
                if not supervised:
                    raise RuntimeError("No supervised completion tokens.")
                optimizer.zero_grad(set_to_none=True)
                lr = args.learning_rate * min(1.0, (completed + 1) / min(10, target or 10))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                loss_mean = 0.0
                for batch, tokens in zip(window, token_counts):
                    seen += len(batch.pop("case_ids"))
                    inputs = {key: torch.tensor(value, dtype=torch.long, device="cuda") for key, value in batch.items()}
                    with torch.autocast(device_type="cuda", dtype=dtype):
                        outputs = model(**inputs)
                        loss = outputs.loss * (tokens / supervised)
                    if not torch.isfinite(loss.detach()).item():
                        raise FloatingPointError("Non-finite training loss.")
                    loss_mean += loss.detach().float().item()
                    scaler.scale(loss).backward()
                    del outputs, inputs, loss
                attempted += 1
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                if not torch.isfinite(norm).item() and not scaler.is_enabled():
                    raise FloatingPointError("Non-finite BF16 gradients.")
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.is_enabled() and scaler.get_scale() < old_scale:
                    skipped += 1
                    print("FP16 overflow: skipped an update.", flush=True)
                    continue
                completed += 1
                loss_values.append(loss_mean)
                entry = {"step": completed, "target_steps": target, "training_loss": round(loss_mean, 6),
                         "examples_seen": seen, "learning_rate": lr,
                         "elapsed_minutes": round((time.perf_counter() - start) / 60, 2),
                         "peak_pytorch_tensor_memory_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
                log.write(json.dumps(entry) + "\n")
                log.flush()
                if completed == 1 or completed % 25 == 0 or completed == target:
                    print(json.dumps(entry), flush=True)
                if time.perf_counter() >= checkpoint_time and time.perf_counter() < deadline:
                    checkpoint = out / f"step-{completed:06d}"
                    save_adapter(checkpoint)
                    checkpoint_time = time.perf_counter() + args.checkpoint_minutes * 60
                    print(f"Saved checkpoint: {checkpoint}", flush=True)
        status = "complete" if completed else "no_updates"
        if not completed:
            raise RuntimeError("Training stopped without an accepted optimizer update.")
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception as exc:
        status = "failed"
        failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        optimizer.zero_grad(set_to_none=True)
        if completed:
            save_adapter(out / "adapter")
        changed = sum(not torch.equal(start_weight, end.detach().cpu()) for start_weight, end in zip(initial, trainable))
        report = {
            "status": status, "error": failure, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "requested_minutes": args.minutes,
            "stop_reason": (("step_limit" if completed == target else "time_limit") if status == "complete" else status),
            "completed_optimizer_updates": completed, "attempted_optimizer_updates": attempted,
            "skipped_fp16_overflows": skipped, "examples_seen": seen,
            "first_training_loss": loss_values[0] if loss_values else None,
            "last_training_loss": loss_values[-1] if loss_values else None,
            "adapter_tensors_changed": changed, "adapter_tensors_total": len(trainable),
            "seconds": round(time.perf_counter() - start, 3),
            "peak_pytorch_tensor_memory_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "adapter": str(out / "adapter") if completed else None,
        }
        write_json(out / "training_summary.json", report)
        print("\nTRAINING SUMMARY\n" + json.dumps(report, indent=2), flush=True)
    return 0 if status == "complete" else 130


if __name__ == "__main__":
    raise SystemExit(main())
