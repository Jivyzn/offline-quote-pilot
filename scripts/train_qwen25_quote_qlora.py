"""Train a small Qwen2.5-3B planner adapter with verified synthetic number roles."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from string import Formatter
import time

from fresh_quotes import PriceIndex, ROOT, prepare
from indexed_plan import SYSTEM_PROMPT, execute_selection, mark_question, messages_for
from quote_rag import PricePassage, apply_plan


MODEL = "Qwen/Qwen2.5-3B-Instruct"
MIB = 2**20
QUOTE_TRAIN = (
    "Ticket {ref}. Our budget is ZAR {budget} for {sku}. Give the largest number of whole pumps before freight.",
    "We can spend at most ZAR {budget} before freight. Request {ref}. What's the biggest whole order of {sku}?",
    "Can we buy even one {sku} without exceeding ZAR {budget}? Give the largest whole count. Reference {same_budget}; ticket {ref}.",
    "Reference {same_price}. We have a cap of ZAR {budget} for {sku}. How many whole units will fit, excluding charges?",
    "Request {ref}. What's the maximum count of {sku} before extras? Our spending limit is ZAR {budget}. Ticket {same_budget}.",
    "Our budget of ZAR {budget} is fixed. Ticket {same_price}; request {ref}. For {sku}, give the most whole pumps we can buy, including zero if needed.",
)
QUOTE_DEV = (
    "Can purchasing get any {sku} units this week? Reference {same_price}. We can spend up to ZAR {budget}; report the affordable whole count before shipping.",
    "For {sku}, tell me the maximum whole order excluding add-ons. Request number {ref}. Keep it within a budget of ZAR {budget}. Ticket {same_budget}.",
    "A ceiling matters more than the ticket for this {sku} enquiry. Ticket {ref}. Count the most whole pumps without going over ZAR {budget} before charges.",
    "We've approved a cap of ZAR {budget}. Reference {same_budget} tracks this. At the listed rate, how many {sku} units fit before any extras?",
)
SHEETS = (
    "Use the current base rate for {sku}: ZAR {price} per pump, before freight.",
    "The supplier's listed cost for {sku} is ZAR {price} per pump. Extras are separate.",
    "Stock item {sku} carries a price of ZAR {price} per pump without additional charges.",
)
OTHER = (
    ("total_cost", "qty", "price",
     "I want {qty} pumps. Ignore ticket {ref}. With a unit price of ZAR {price}, what is the total before fees?",
     "Reference {ref}. The rate is ZAR {price} each. For an order of {qty} pumps, what will the items cost?"),
    ("total_flow", "qty", "flow",
     "Ticket {ref}. We run {qty} pumps, each providing {flow} L/min. Assume the flows add. What is the combined flow?",
     "Each unit contributes {flow} L/min. What combined flow do we get from {qty} parallel pumps if their flows add? Ref {ref}."),
    ("min_pumps", "demand", "flow",
     "Each pump gives {flow} L/min. Ref {ref}. What is the minimum whole count for a demand of {demand} L/min?",
     "How few pumps do I need to reach at least {demand} L/min if each contributes {flow} L/min? Request {ref}."),
    ("flow_per_hour", "flow", None,
     "Convert the flow of {flow} L/min to litres per hour. File it under ticket {ref}.",
     "Reference {ref}. Our meter reads {flow} litres each minute; what is the hourly flow?"),
    ("remaining_items", "qty", "delivered",
     "Order ticket {ref} covers {qty} pumps. Delivered: {delivered} pumps. How many remain to deliver?",
     "We have received {delivered} units against a {qty}-pump order. Ref {ref}. How many are outstanding?"),
    (None, None, None,
     "Ticket {ref}. I can spend up to ZAR {budget}, but no price per pump is available. How many can I purchase?",
     "Can we quote an affordable count? Reference {ref}; my budget is ZAR {budget}, and the unit rate hasn't been supplied."),
)
KINDS = ("exact", "cent_below", "cent_above", "zero", "under_unit_price", "between_multiples")


def zar(cents):
    value, fraction = divmod(cents, 100)
    return f"{value:,}.{fraction:02d}"


def choose_labels(pattern, op, a, b):
    fields = [f for _, f, _, _ in Formatter().parse(pattern) if f and f != "sku"]
    if len(fields) != len(set(fields)):
        raise ValueError("Use distinct field names for each occurrence, even when values repeat.")
    labels = {field: f"N{i}" for i, field in enumerate(fields, 1)}
    return {"op": op, "a": labels.get(a), "b": labels.get(b)}


def compact_plan(plan):
    return json.dumps(plan, separators=(",", ":"))


def make_quotes(split, rng):
    train = split == "train"
    templates = QUOTE_TRAIN if train else QUOTE_DEV
    sku_start = 301 if train else 401
    for repeat in range(12 if train else 4):
        for template_no, template in enumerate(templates):
            sheet = SHEETS[(repeat + template_no + (0 if train else 1)) % len(SHEETS)]
            for kind_no, kind in enumerate(KINDS):
                case_no = (repeat * len(templates) + template_no) * len(KINDS) + kind_no
                sku = f"BP-{sku_start + (case_no % 37)}"
                price_cents = rng.randrange(4_525, 145_001)
                exact_cents = rng.randrange(2, 120) * price_cents
                budget_cents = (exact_cents, exact_cents - 1, exact_cents + 1, 0,
                                price_cents - 1, exact_cents + rng.randrange(5, price_cents))[kind_no]
                values = {"sku": sku, "price": zar(price_cents), "budget": zar(budget_cents),
                          "ref": rng.randrange(4_100_000, 7_600_000),
                          "same_budget": zar(budget_cents), "same_price": zar(price_cents)}
                question = template.format(**values)
                doc = PricePassage(f"synthetic-{split}-{case_no}", sku, True, sheet.format(**values))
                request = prepare(question, PriceIndex([doc]))
                labels = choose_labels(template + "\n" + sheet, "max_affordable", "budget", "price")
                if request.context is None or (request.budget_label, request.price_label) != (labels["a"], labels["b"]):
                    raise ValueError(f"Synthetic quote has unsupported roles: {question} ({request.missing})")
                target = compact_plan(labels)
                quote = apply_plan(request, target)
                if (quote["status"], quote["answer"], quote["sources"]) != (
                    "quoted", budget_cents // price_cents, [doc.id]
                ):
                    raise ValueError(f"Quote reference verifier failed: {question}")
                yield (f"{split}-quote-{case_no:04d}", kind, request.context, target)


def make_other(split, rng):
    train = split == "train"
    for repeat in range(48 if train else 8):
        for i, (op, a, b, train_template, dev_template) in enumerate(OTHER):
            template = train_template if train else dev_template
            qty, flow, demand = rng.randrange(2, 181), rng.randrange(6, 133), rng.randrange(100, 3000)
            delivered = rng.randrange(1, qty + 1)
            cents = rng.randrange(3_600, 120_001)
            question = template.format(qty=qty, flow=flow, demand=demand, delivered=delivered,
                                       price=zar(cents), budget=zar(cents * rng.randrange(8, 60)),
                                       ref=rng.randrange(100_000, 999_999))
            target = compact_plan(choose_labels(template, op, a, b))
            context = mark_question(question)
            outcome = execute_selection(target, context)
            if op is None:
                correct = outcome.status == "abstained"
            else:
                expected = (Decimal(qty * cents) / 100, qty * flow, (demand + flow - 1) // flow,
                            flow * 60, qty - delivered)[i]
                correct = outcome.status == "computed" and json.loads(outcome.answer, parse_float=Decimal)["answer"] == expected
            if not correct:
                raise ValueError(f"Arithmetic reference verifier failed: {question}")
            yield (f"{split}-other-{repeat:03d}-{i}", op or "abstain", context, target)


def build_data():
    splits = {}
    manifest = {"prompt_sha256": sha256(SYSTEM_PROMPT.encode()).hexdigest(), "synthetic_only": True}
    for split, seed in (("train", 8760), ("validation", 8761)):
        rng = random.Random(seed)
        rows = list(make_quotes(split, rng)) + list(make_other(split, rng))
        payload = json.dumps([(key, kind, context.text, target) for key, kind, context, target in rows]).encode()
        manifest[split] = {"examples": len(rows), "sha256": sha256(payload).hexdigest(),
                           "by_kind": dict(Counter(row[1] for row in rows))}
        splits[split] = rows
    train_text = {row[2].text for row in splits["train"]}
    dev_text = {row[2].text for row in splits["validation"]}
    if train_text & dev_text or len(train_text) != len(splits["train"]) or len(dev_text) != len(splits["validation"]):
        raise ValueError("Unexpected duplicate synthetic prompt.")
    return splits, manifest


def encode_example(tokenizer, row):
    key, _, context, target = row
    prompt = tokenizer.apply_chat_template(messages_for(context), tokenize=False, add_generation_prompt=True)
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    completion = tokenizer.encode(target, add_special_tokens=False) + [tokenizer.eos_token_id]
    if not prefix or len(completion) < 2 or any(type(t) is not int or t < 0 for t in prefix + completion):
        raise ValueError(f"Bad token list: {key}")
    # Each logit predicts the next token; the last prompt token predicts the first JSON token.
    return key, prefix + completion[:-1], completion


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def train(args, rows, manifest, *, start_adapter=None, run_prefix="qwen25-3b-qlora"):
    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA device. Use the same WSL virtual environment as the quote benchmark.")
    seed = args.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    parent_config = None
    revision = None
    if start_adapter is not None:
        start_adapter = Path(start_adapter).resolve()
        parent = json.loads((start_adapter / "adapter_config.json").read_text(encoding="utf-8"))
        parent_config = json.loads((start_adapter.parent / "training_config.json").read_text(encoding="utf-8"))
        revision = parent.get("revision")
        if (parent.get("base_model_name_or_path") != MODEL or not revision
                or parent_config.get("revision") != revision or parent_config.get("base") != "NF4 with nested quantization"):
            raise ValueError("Starting adapter and run metadata do not describe the same Qwen NF4 model.")
    snapshot = Path(snapshot_download(MODEL, revision=revision, local_files_only=True,
                                      allow_patterns=["*.json", "*.safetensors", "*.txt"]))
    if revision is not None and snapshot.name != revision:
        raise ValueError(f"Expected checkpoint {revision}, got {snapshot.name}.")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if type(tokenizer.eos_token_id) is not int or tokenizer.eos_token_id < 0:
        raise ValueError("Expected a numeric EOS token ID.")
    examples = [encode_example(tokenizer, row) for row in rows]
    rng = random.Random(seed)
    rng.shuffle(examples)
    longest = max(range(len(examples)), key=lambda i: len(examples[i][1]))
    examples[0], examples[longest] = examples[longest], examples[0]
    print(f"Tokenization passed: {len(examples)} training prompts; longest input {len(examples[0][1])} tokens.", flush=True)

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if parent_config is not None:
        dtype = {"torch.bfloat16": torch.bfloat16, "torch.float16": torch.float16}[parent_config["compute_dtype"]]
    free, total = torch.cuda.mem_get_info(0)
    print(f"CUDA: {torch.cuda.get_device_name(0)}; {free / MIB:.0f}/{total / MIB:.0f} MiB free. Loading frozen NF4 base.", flush=True)
    torch.cuda.reset_peak_memory_stats(0)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    base = AutoModelForCausalLM.from_pretrained(
        snapshot, dtype=dtype, local_files_only=True, device_map={"": 0},
        quantization_config=quant, attn_implementation="sdpa",
    )
    if not getattr(base, "is_loaded_in_4bit", False):
        raise RuntimeError("Expected a four-bit base model.")
    base.requires_grad_(False)
    # Keep the frozen tied embedding and vocabulary head at 16 bits on the 4 GB GPU.
    # Qwen2 RMSNorm already computes its variance in FP32.
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    if start_adapter is None:
        config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"],
                            bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(base, config)
    else:
        print(f"Starting from {start_adapter} with a new optimizer.", flush=True)
        model = PeftModel.from_pretrained(base, start_adapter, is_trainable=True, local_files_only=True)
    model.train()
    config = model.peft_config["default"]
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name or not p.is_cuda for name, p in trainable):
        raise RuntimeError("Only CUDA LoRA adapter weights should be trainable.")
    parameters = [p for _, p in trainable]
    initial = [p.detach().cpu().clone() for p in parameters]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.01, foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16, init_scale=512)
    model.print_trainable_parameters()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "runs" / f"{run_prefix}-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "training_config.json", {"dataset": manifest, "model": MODEL, "revision": snapshot.name,
               "seed": seed, "max_updates": args.steps, "microbatch": 1, "gradient_accumulation": args.accum,
               "learning_rate": args.lr, "compute_dtype": str(dtype), "base": "NF4 with nested quantization", "rank": config.r,
               "start_adapter": str(start_adapter) if start_adapter is not None else None,
               "lora_alpha": config.lora_alpha, "target_modules": sorted(config.target_modules), "loss": "next-token JSON and EOS only"})
    start = time.perf_counter()
    seen = 0
    losses = []
    print(f"Training {args.steps} updates with {args.accum} examples each. Output: {out}", flush=True)
    with (out / "training_log.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, args.steps + 1):
            window = []
            for _ in range(args.accum):
                if seen and seen % len(examples) == 0:
                    rng.shuffle(examples)
                window.append(examples[seen % len(examples)])
                seen += 1
            supervised = sum(len(target) for _, _, target in window)
            optimizer.zero_grad(set_to_none=True)
            mean_loss = 0.0
            for _, ids, target in window:
                input_ids = torch.tensor([ids], device="cuda", dtype=torch.long)
                targets = torch.tensor(target, device="cuda", dtype=torch.long)
                with torch.autocast(device_type="cuda", dtype=dtype):
                    answer_logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=len(targets)).logits[0]
                    loss = torch.nn.functional.cross_entropy(answer_logits.float(), targets, reduction="sum") / supervised
                value = loss.detach().item()
                if not math.isfinite(value):
                    raise FloatingPointError("Non-finite training loss.")
                scaler.scale(loss).backward()
                mean_loss += value
                del answer_logits, loss, input_ids, targets
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0).item()
            if not math.isfinite(grad_norm) or grad_norm == 0:
                raise FloatingPointError(f"No usable gradient at step {step}: {grad_norm}")
            scaler.step(optimizer)
            scaler.update()
            losses.append(mean_loss)
            entry = {"step": step, "examples_seen": seen, "training_loss": round(mean_loss, 6),
                     "grad_norm": round(grad_norm, 6),
                     "peak_pytorch_cuda_allocated_mib": round(torch.cuda.max_memory_allocated(0) / MIB, 1)}
            log.write(json.dumps(entry) + "\n")
            log.flush()
            if step <= 5 or step % 10 == 0 or step == args.steps:
                print(json.dumps(entry), flush=True)
    changed = sum(not torch.equal(p.detach().cpu(), old) for p, old in zip(parameters, initial))
    if not changed:
        raise RuntimeError("The optimizer did not change the LoRA adapter.")
    model.peft_config["default"].base_model_name_or_path = MODEL
    model.peft_config["default"].revision = snapshot.name
    adapter = out / "adapter"
    model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
    summary = {"status": "complete", "completed_updates": args.steps, "examples_seen": seen,
               "trainable_parameters": sum(p.numel() for p in parameters), "changed_adapter_tensors": changed,
               "first_loss": losses[0], "last_loss": losses[-1], "seconds": round(time.perf_counter() - start, 2),
               "peak_pytorch_cuda_allocated_mib": round(torch.cuda.max_memory_allocated(0) / MIB, 1),
               "peak_pytorch_cuda_reserved_mib": round(torch.cuda.max_memory_reserved(0) / MIB, 1),
               "adapter": str(adapter.relative_to(ROOT)), "notice": "Training loss is not validation accuracy."}
    write_json(out / "training_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-data", action="store_true", help="Verify synthetic role labels and answers on CPU, without model weights.")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.steps, args.accum) < 1 or not 0 < args.lr < 1:
        parser.error("Require positive steps and accumulation, and learning rate between zero and one.")
    data, manifest = build_data()
    print("DATA CHECK\n" + json.dumps(manifest, indent=2), flush=True)
    if args.check_data:
        return
    import torch
    try:
        train(args, data["train"], manifest)
    except torch.cuda.OutOfMemoryError as exc:
        raise SystemExit(f"CUDA could not fit the training run. Report the last printed stage and the memory numbers.\n{exc}") from exc


if __name__ == "__main__":
    main()
