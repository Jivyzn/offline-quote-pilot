"""Continue the refined Qwen2.5-3B planner on CUDA under a wall-clock budget."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import signal
from tempfile import TemporaryDirectory
import time

from evaluate_qwen25_quote_qlora import Example, check_suites, evaluate, load_eval_model, paired, summarize
from qwen25_planner_long_data import build_long_data
from refine_qwen25_quote_qlora import role_examples
from train_qwen25_quote_qlora import MIB, MODEL, ROOT, encode_example, write_json


PRECISION = "NF4 with nested quantization"
EFFECTIVE_BATCH = 8
MICROBATCHES = (4, 2, 1)


def label_batch(rows, pad_id):
    """Left pad inputs and right-align the supervised next-token suffixes."""
    width = max(len(ids) for _, ids, _ in rows)
    suffix = max(len(target) for _, _, target in rows)
    ids_out, masks, targets = [], [], []
    for _, ids, target in rows:
        padding = width - len(ids)
        ids_out.append([pad_id] * padding + ids)
        masks.append([0] * padding + [1] * len(ids))
        targets.append([-100] * (suffix - len(target)) + target)
    return ids_out, masks, targets


def backward_window(torch, model, scaler, window, microbatch, pad_id, dtype):
    supervised = sum(len(target) for _, _, target in window)
    summed = torch.zeros((), device="cuda:0")
    for i in range(0, len(window), microbatch):
        packed = label_batch(window[i:i + microbatch], pad_id)
        ids, mask, target = [torch.tensor(field, device="cuda:0", dtype=torch.long) for field in packed]
        positions = (mask.cumsum(-1) - 1).clamp_min_(0)
        with torch.autocast(device_type="cuda", dtype=dtype):
            logits = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                           use_cache=False, logits_to_keep=target.shape[-1]).logits
            loss = torch.nn.functional.cross_entropy(
                logits.float().flatten(0, 1), target.flatten(), reduction="sum", ignore_index=-100,
            ) / supervised
        scaler.scale(loss).backward()
        summed += loss.detach()
        del logits, loss, ids, mask, target, positions
    return float(summed.item())


def preflight(torch, model, optimizer, scaler, examples, pad_id, dtype, choice):
    sizes = MICROBATCHES if choice == "auto" else (int(choice),)
    longest = sorted(examples, key=lambda row: len(row[1]), reverse=True)[:max(sizes)]
    for size in sizes:
        torch.cuda.reset_peak_memory_stats(0)
        try:
            # Leave room in the trial for AdamW's state and update temporaries.
            reserve = torch.empty(64 * MIB, dtype=torch.uint8, device="cuda:0")
            try:
                loss = backward_window(torch, model, scaler, longest[:size], size, pad_id, dtype)
                torch.cuda.synchronize(0)
            finally:
                del reserve
        except torch.cuda.OutOfMemoryError:
            print(f"CUDA trial: microbatch {size} ran out of memory.", flush=True)
        else:
            if not math.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in the microbatch {size} trial.")
            peak = torch.cuda.max_memory_reserved(0) / MIB
            print(f"CUDA trial passed: microbatch {size}; peak reserved {peak:.0f} MiB with trial buffer.", flush=True)
            return size
        finally:
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
    raise RuntimeError("No tested microbatch fits CUDA. Close other GPU apps and retry.")


def anchor_metadata(adapter):
    weights = adapter / "adapter_model.safetensors"
    if not weights.is_file() or not weights.stat().st_size:
        raise ValueError(f"Adapter weights missing at {weights}")
    peft_config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    run_config = json.loads((adapter.parent / "training_config.json").read_text(encoding="utf-8"))
    revision = peft_config.get("revision")
    if (peft_config.get("base_model_name_or_path") != MODEL or not revision
            or run_config.get("revision") != revision or run_config.get("base") != PRECISION
            or run_config.get("compute_dtype") not in ("torch.bfloat16", "torch.float16")):
        raise ValueError("Adapter and training configuration do not match the expected Qwen2.5-3B NF4 setup.")
    return run_config


def init_cuda(torch):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Activate your working WSL venv before launching.")
    torch.cuda.init()
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)


def ensure_gpu(model):
    offloaded = [name for name, tensor in model.named_parameters() if not tensor.is_cuda or tensor.device.index != 0]
    if offloaded:
        raise RuntimeError(f"Model parameters must stay on cuda:0, found offloaded weights: {offloaded[:3]}")


def save_adapter(model, path):
    with TemporaryDirectory(prefix=".save-adapter-", dir=path.parent) as temp:
        payload = Path(temp) / "adapter"
        model.save_pretrained(payload, safe_serialization=True, save_embedding_layers=False)
        weights = payload / "adapter_model.safetensors"
        if not weights.is_file() or not weights.stat().st_size:
            raise RuntimeError("Save did not write a nonempty adapter.")
        payload.rename(path)


def save_checkpoint(model, out, step, config, progress):
    root = out / "checkpoints"
    root.mkdir(exist_ok=True)
    path = root / f"step-{step:06d}"
    with TemporaryDirectory(prefix=".save-checkpoint-", dir=root) as temp:
        payload = Path(temp) / "snapshot"
        payload.mkdir()
        save_adapter(model, payload / "adapter")
        write_json(payload / "training_config.json", config)
        write_json(payload / "progress.json", progress)
        payload.rename(path)
    print(f"Checkpoint saved: {path / 'adapter'}", flush=True)
    return path / "adapter"


def rate_for(base, step, elapsed, budget):
    warmup = min(step / 20, 1.0)
    decay = 0.1 + 0.9 * (1 + math.cos(math.pi * min(elapsed / budget, 1.0))) / 2
    return base * warmup * decay


def training_loop(torch, model, optimizer, scaler, parameters, examples, pad_id, dtype, microbatch, args, config, out):
    budget, interval = args.minutes * 60, args.checkpoint_minutes * 60
    initial = [p.detach().cpu().clone() for p in parameters]
    requested_stop = []

    def stop(signum, _frame):
        if not requested_stop:
            requested_stop.append(signal.Signals(signum).name)

    handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    order = list(range(len(examples)))
    rng = random.Random(args.seed)
    rng.shuffle(order)
    samples = updates = 0
    first_loss = last_loss = None
    last_checkpoint = None
    recent = []
    started = time.perf_counter()
    next_save, next_print = interval, 0

    def report(status, reason):
        return {"status": status, "stop_reason": reason, "completed_updates": updates,
                "examples_seen": samples, "epochs_equivalent": round(samples / len(examples), 3),
                "training_seconds": round(time.perf_counter() - started, 2), "target_minutes": args.minutes,
                "first_training_loss": first_loss, "last_training_loss": last_loss, "microbatch": microbatch,
                "peak_pytorch_cuda_allocated_mib": round(torch.cuda.max_memory_allocated(0) / MIB, 1),
                "peak_pytorch_cuda_reserved_mib": round(torch.cuda.max_memory_reserved(0) / MIB, 1),
                "latest_checkpoint": str(last_checkpoint) if last_checkpoint else None}

    print(f"Training clock started: {args.minutes:g} min; {EFFECTIVE_BATCH} examples/update; logs under {out}", flush=True)
    try:
        with (out / "training_log.jsonl").open("w", encoding="utf-8", buffering=1) as log:
            while not requested_stop and time.perf_counter() - started < budget:
                if args.max_updates is not None and updates >= args.max_updates:
                    break
                window = []
                for index in range(samples, samples + EFFECTIVE_BATCH):
                    if index and index % len(order) == 0:
                        rng.shuffle(order)
                    window.append(examples[order[index % len(order)]])
                for group in optimizer.param_groups:
                    group["lr"] = rate_for(args.lr, updates + 1, time.perf_counter() - started, budget)
                while True:
                    optimizer.zero_grad(set_to_none=True)
                    try:
                        loss = backward_window(torch, model, scaler, window, microbatch, pad_id, dtype)
                    except torch.cuda.OutOfMemoryError:
                        if args.microbatch != "auto" or microbatch == 1:
                            raise
                    else:
                        break
                    # Retry the same update before AdamW has changed any weights.
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    microbatch //= 2
                    print(f"CUDA memory changed; retrying update {updates + 1} with microbatch {microbatch}.", flush=True)
                if not math.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at update {updates + 1}.")
                scaler.unscale_(optimizer)
                norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0).item())
                if not math.isfinite(norm):
                    raise FloatingPointError(f"Non-finite gradient at update {updates + 1}.")
                scaler.step(optimizer)
                scaler.update()
                torch.cuda.synchronize(0)
                updates += 1
                samples += len(window)
                elapsed = time.perf_counter() - started
                first_loss = loss if first_loss is None else first_loss
                last_loss = loss
                recent.append(loss)
                recent = recent[-50:]
                entry = {"update": updates, "examples_seen": samples, "training_seconds": round(elapsed, 2),
                         "minutes_left": round(max(0.0, budget - elapsed) / 60, 1), "loss": round(loss, 7),
                         "avg_loss_50": round(sum(recent) / len(recent), 7), "grad_norm": round(norm, 6),
                         "lr": optimizer.param_groups[0]["lr"], "microbatch": microbatch,
                         "examples_per_second": round(samples / elapsed, 2),
                         "peak_reserved_mib": round(torch.cuda.max_memory_reserved(0) / MIB, 1)}
                log.write(json.dumps(entry) + "\n")
                if updates <= 3 or elapsed >= next_print:
                    print(json.dumps(entry), flush=True)
                    next_print = elapsed + 30
                if updates == 1 or elapsed >= next_save:
                    last_checkpoint = save_checkpoint(model, out, updates, config, entry)
                    if elapsed >= next_save:
                        next_save = (math.floor(elapsed / interval) + 1) * interval
        reason = (requested_stop[0] if requested_stop else
                  "update_limit" if args.max_updates is not None and updates >= args.max_updates else "time_budget")
        adapter = None
        changed = sum(not torch.equal(p.detach().cpu(), old) for p, old in zip(parameters, initial))
        if updates:
            if not changed:
                raise RuntimeError("The optimizer did not change any adapter tensor.")
            adapter = out / "adapter"
            save_adapter(model, adapter)
        summary = {**report("stopped" if requested_stop else "complete", reason),
                   "adapter": str(adapter) if adapter else None, "changed_adapter_tensors": changed,
                   "notice": "Training loss is not validation accuracy."}
        write_json(out / "training_summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
        if adapter:
            print(f"Candidate adapter: {adapter}", flush=True)
    except Exception as exc:
        write_json(out / "training_summary.json", report("failed", f"{type(exc).__name__}: {exc}"))
        if last_checkpoint:
            print(f"Last complete checkpoint: {last_checkpoint}", flush=True)
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def train(args, rows, manifest):
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    anchor = args.anchor.resolve()
    parent = anchor_metadata(anchor)
    out = (args.output_dir or ROOT / "runs" / (
        "qwen25-3b-planner-timed-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )).resolve()
    if out.exists():
        raise ValueError(f"Choose a new output directory: {out}")
    init_cuda(torch)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dtype = {"torch.bfloat16": torch.bfloat16, "torch.float16": torch.float16}[parent["compute_dtype"]]
    revision = parent["revision"]
    snapshot = Path(snapshot_download(MODEL, revision=revision, local_files_only=True,
                                      allow_patterns=["*.json", "*.safetensors", "*.txt"]))
    if snapshot.name != revision:
        raise ValueError(f"Expected cached revision {revision} but got {snapshot.name}.")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if type(tokenizer.eos_token_id) is not int or tokenizer.eos_token_id < 0:
        raise ValueError("Tokenizer needs a numeric EOS token ID.")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    examples = [encode_example(tokenizer, row) for row in rows]
    print(f"Tokenized {len(examples):,} examples; longest input {max(len(row[1]) for row in examples)} tokens.", flush=True)

    free, total = torch.cuda.mem_get_info(0)
    gpu = torch.cuda.get_device_name(0)
    print(f"{gpu}: {free / MIB:.0f}/{total / MIB:.0f} MiB free; loading the frozen base on cuda:0.", flush=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=dtype)
    base = AutoModelForCausalLM.from_pretrained(snapshot, dtype=dtype, local_files_only=True,
                                               device_map={"": 0}, quantization_config=quant, attn_implementation="sdpa")
    if not getattr(base, "is_loaded_in_4bit", False):
        raise RuntimeError("The base did not load in 4-bit mode.")
    base.requires_grad_(False)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model = PeftModel.from_pretrained(base, anchor, is_trainable=True, local_files_only=True).train()
    ensure_gpu(model)
    config = model.peft_config["default"]
    config.base_model_name_or_path = MODEL
    config.revision = revision
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name for name, _ in trainable):
        raise RuntimeError("Expected only LoRA adapter parameters to be trainable.")
    params = [p for _, p in trainable]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16, init_scale=512)
    model.print_trainable_parameters()
    microbatch = preflight(torch, model, optimizer, scaler, examples, pad_id, dtype, args.microbatch)
    torch.cuda.reset_peak_memory_stats(0)
    out.mkdir(parents=True, exist_ok=False)
    run = {"model": MODEL, "revision": revision, "compute_dtype": str(dtype), "base": PRECISION,
           "device": "cuda:0", "gpu": gpu, "start_adapter": str(anchor), "trainable_parameters": sum(p.numel() for p in params),
           "rank": config.r, "lora_alpha": config.lora_alpha, "target_modules": sorted(config.target_modules),
           "dataset": manifest, "seed": args.seed, "target_minutes": args.minutes, "checkpoint_minutes": args.checkpoint_minutes,
           "learning_rate": args.lr, "lr_schedule": "20-update warmup; elapsed-time cosine decay to 10%",
           "effective_batch": EFFECTIVE_BATCH, "initial_microbatch": microbatch, "loss": "next-token JSON and EOS only",
           "packages": {name: version(name) for name in ("torch", "transformers", "peft", "bitsandbytes")}}
    write_json(out / "training_config.json", run)
    training_loop(torch, model, optimizer, scaler, params, examples, pad_id, dtype, microbatch, args, run, out)


def compare(args, splits, manifest):
    import torch

    anchor, candidate = args.anchor.resolve(), args.candidate.resolve()
    before, after = anchor_metadata(anchor), anchor_metadata(candidate)
    name = args.suite
    if after.get("start_adapter") != str(anchor) or any(before[k] != after[k] for k in ("revision", "compute_dtype", "base")):
        raise ValueError("The candidate must descend from this anchor and use the same base and precision.")
    digest = manifest[name]["sha256"]
    if after["dataset"][name]["sha256"] != digest or after["dataset"]["prompt_sha256"] != manifest["prompt_sha256"]:
        raise ValueError("This comparison's prompts no longer match the candidate's training manifest.")
    rows = list(role_examples(training=False)) if name == "prior_unseen" else splits[name]
    items = [Example(key, kind, context, target) for key, kind, context, target in rows]
    check_suites({name: (items, digest)})
    init_cuda(torch)
    model, tokenizer, _ = load_eval_model(torch, anchor)
    model.load_adapter(candidate, adapter_name="timed", is_trainable=False, local_files_only=True)
    ensure_gpu(model)
    records, scores = {}, {}
    for label, slot in (("anchor", "default"), ("candidate", "timed")):
        model.set_adapter(slot)
        model.requires_grad_(False).eval()
        records[label], seconds = evaluate(torch, model, tokenizer, items, args.batch_size, f"{name} {label}")
        scores[label] = {**summarize("validation", records[label]), "seconds": seconds}
    delta = paired(records["anchor"], records["candidate"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = candidate.parent / f"compare-{name}-{stamp}.json"
    write_json(out, {"suite": name, "dataset_sha256": digest, "anchor": str(anchor), "candidate": str(candidate),
                     "revision": after["revision"], "scores": scores, "paired": delta, "predictions": records})
    print(f"{name}: {scores['anchor']['passed']}/{len(items)} -> {scores['candidate']['passed']}/{len(items)} exact plans; "
          f"{delta['fixed']} fixed, {delta['regressed']} regressed. Saved {out}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Verify the synthetic data on CPU without loading weights.")
    training = commands.add_parser("train", help="Train the adapter on cuda:0.")
    training.add_argument("--anchor", type=Path, required=True)
    training.add_argument("--output-dir", type=Path)
    training.add_argument("--minutes", type=float, default=180.0)
    training.add_argument("--checkpoint-minutes", type=float, default=30.0)
    training.add_argument("--max-updates", type=int, help="Optional earlier stop; useful for a quick CUDA smoke run.")
    training.add_argument("--microbatch", choices=("auto", "4", "2", "1"), default="auto")
    training.add_argument("--lr", type=float, default=2e-5)
    training.add_argument("--seed", type=int, default=42)
    evaluation = commands.add_parser("compare", help="Compare a saved candidate against the starting adapter.")
    evaluation.add_argument("--anchor", type=Path, required=True)
    evaluation.add_argument("--candidate", type=Path, required=True)
    evaluation.add_argument("--suite", choices=("validation", "prior_unseen", "test"), default="validation")
    evaluation.add_argument("--batch-size", type=int, default=4)
    args = cli.parse_args()
    if args.command == "train":
        if (not all(math.isfinite(x) and x > 0 for x in (args.minutes, args.checkpoint_minutes))
                or not 0 < args.lr < 1 or (args.max_updates is not None and args.max_updates < 1)):
            cli.error("Times and update limit must be positive; learning rate must be between zero and one.")
        anchor_metadata(args.anchor.resolve())
    if args.command == "compare" and args.batch_size < 1:
        cli.error("Comparison batch size must be positive.")
    splits, manifest = build_long_data()
    print(f"Data verified: {manifest['train']['examples']:,} training examples ({manifest['new_train']['examples']:,} new, "
          f"{manifest['replay']['examples']:,} replay), {manifest['validation']['examples']} validation, "
          f"{manifest['test']['examples']} new held-out test examples.", flush=True)
    if args.command == "check":
        print(json.dumps(manifest, indent=2))
    elif args.command == "train":
        train(args, splits["train"], manifest)
    else:
        compare(args, splits, manifest)


if __name__ == "__main__":
    main()
