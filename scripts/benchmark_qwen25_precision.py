"""Benchmark the 3B quote planner at higher CUDA weight precision."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time

from fresh_quotes import ROOT, DATA, Case, PriceIndex, grade, prepare, stats
from evaluate_quotes import PRICE_CENTS
from indexed_plan import SYSTEM_PROMPT, messages_for

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
FRESH_FILE = ROOT / "benchmarks/fresh-quotes-v1/cases.json"
MIB = 2**20
MAX_NEW_TOKENS = 128


def zar(cents):
    whole, remainder = divmod(cents, 100)
    return f"{whole:,}.{remainder:02d}"


def challenge_cases():
    """New evaluation questions with counts calculated in integer cents."""
    for offset, price in enumerate(PRICE_CENTS):
        sku = f"BP-{101 + offset}"
        ref = 8_600_000 + 11 * offset
        exact = (24 + 3 * offset) * price
        amount_pair = (
            f"Ticket {ref}. The ZAR total is in the budget field, not the reference field. "
            f"Reference {{amount}}. For {sku} my budget is ZAR {{amount}}. "
            f"Request {zar(price)}. How many whole pumps can we order before fees?"
        )
        variants = (
            ("exact", exact, amount_pair),
            ("cent-below", exact - 1, amount_pair),
            ("cent-above", exact + 1, amount_pair),
            ("zero", 0, f"On ticket {ref}, I can spend up to ZAR {{amount}}. Can we afford any {sku} pumps? Give the whole count before charges."),
            ("subunit", price - 1, f"Reference {zar(price)}. I have a cap of ZAR {{amount}} for {sku}. What is the largest order of whole pumps before extras? Ticket {ref}."),
            ("large", (147 + offset * 13) * price + price // 2, f"Request {ref}. I only need the whole {sku} count without freight or other extras. Spending limit is ZAR {{amount}}. Reference {ref + 1}."),
            ("budget-last", (7 + offset) * price + price // 3, f"Please return a count of whole {sku} units before delivery charges. Ticket {ref}. Reference {ref + 3}. I can spend at most ZAR {{amount}}."),
            ("cap-first", (11 + offset) * price + 17, f"There is a cap of ZAR {{amount}} before extras. Ticket {ref}. Could you give us the largest quantity of {sku} you can quote? Reference {{amount}}."),
        )
        for label, budget, template in variants:
            yield Case(f"challenge-{sku}-{label}", template.format(amount=zar(budget)), f"{sku}-CURRENT", budget // price)

    for offset in range(6):
        sku = f"BP-{101 + offset}"
        amount = zar((offset + 8) * PRICE_CENTS[offset] - 1)
        ref = 419_700 + offset
        variants = (
            ("missing-budget", f"What is the largest whole order of {sku} pumps? Ticket {ref}. Purchasing has not set the spending limit.", f"{sku}-CURRENT", "specify_one_explicit_zar_budget"),
            ("multiple-budgets", f"Reference {ref}. For {sku}, there is a cap of ZAR {amount} or a budget of ZAR 900.00, depending on approval. How many pumps?", f"{sku}-CURRENT", "specify_one_explicit_zar_budget"),
            ("unverified-number", f"For this order my budget is ZAR {amount}. {sku} pumps are meant for a bay numbered {offset + 41}. Ticket {ref}. How many can we buy?", f"{sku}-CURRENT", "unverified_number_roles"),
            ("multiple-skus", f"I can spend up to ZAR {amount}. How many whole {sku} pumps or BP-112 pumps will we get? Ticket {ref}.", None, "specify_one_pump_code"),
            ("archive-only", f"Ticket {ref}. We can spend at most ZAR {amount} for BP-801. How many can we order before fees?", None, "no_current_price_sheet"),
            ("unknown-sku", f"What is the most BP-{951 + offset} pumps I can order without exceeding ZAR {amount}? Reference {ref}.", None, "no_current_price_sheet"),
            ("multiple-sheets", f"Reference {ref}. I have a budget of ZAR {amount}. How many whole BP-802 pumps can we buy at today's rate?", None, "multiple_current_price_sheets"),
            ("missing-price", f"For BP-803, how many can we get with a budget of ZAR {amount} before delivery? Request {ref}.", "BP-803-CURRENT", "need_one_verified_unit_price"),
        )
        for label, question, passage, reason in variants:
            yield Case(f"clarify-{label}-{offset + 1:02d}", question, passage, None, reason)


def prepare_suite(name, cases, index):
    prepared = []
    failed = []
    for case in cases:
        request = prepare(case.question, index)
        reference = None
        if request.context is not None:
            reference = json.dumps({"op": "max_affordable", "a": request.budget_label, "b": request.price_label})
        if not grade(case, request, reference)["pass"]:
            failed.append(case.id)
        prepared.append((case, request))
    if failed:
        raise SystemExit(f"{name} reference check failed: {', '.join(failed)}")
    print(f"{name}: {len(cases)}/{len(cases)} reference checks passed (no model used).", flush=True)
    return prepared


def tail_capacity(layer_bytes, budget):
    used = count = 0
    for cost in reversed(layer_bytes[1:]):  # Keep at least one block on the CPU.
        if used + cost > budget:
            break
        used += cost
        count += 1
    return count


def choose_placement(layer_bytes, budget, head_bytes, requested_layers, gpu_format):
    with_head = tail_capacity(layer_bytes, budget - head_bytes)
    without_head = tail_capacity(layer_bytes, budget)
    if requested_layers is not None:
        return min(requested_layers, without_head), requested_layers <= with_head
    # In NF4 the FP16 vocabulary head costs as much VRAM as many blocks. Keep
    # it on CPU if that lets us move substantially more work onto CUDA.
    if gpu_format == "nf4" and without_head - with_head > 4:
        return without_head, False
    if gpu_format == "int8" and with_head * 2 <= len(layer_bytes) < without_head * 2:
        return without_head, False
    return (with_head, True) if with_head else (without_head, False)


def quantize_cuda_block(torch, bnb, block, device, gpu_format):
    for parent in tuple(block.modules()):
        for name, source in tuple(parent.named_children()):
            if not isinstance(source, torch.nn.Linear):
                continue
            if gpu_format == "int8":
                quantized = bnb.nn.Linear8bitLt(
                    source.in_features, source.out_features, bias=source.bias is not None,
                    has_fp16_weights=False, threshold=6.0, device="meta",
                )
                # LLM.int8 packs the weight on a CPU-to-CUDA move. Do not move
                # the source block first, or this path can retain FP16 weights.
                quantized.weight = bnb.nn.Int8Params(
                    source.weight.detach().half(), has_fp16_weights=False, requires_grad=False,
                )
            else:
                quantized = bnb.nn.Linear4bit(
                    source.in_features, source.out_features, bias=source.bias is not None,
                    compute_dtype=torch.float16, compress_statistics=True, quant_type="nf4", device="meta",
                )
                quantized.weight = bnb.nn.Params4bit(
                    source.weight.detach(), requires_grad=False, compress_statistics=True,
                    quant_type="nf4", module=quantized,
                )
            if source.bias is not None:
                quantized.bias = torch.nn.Parameter(source.bias.detach().half(), requires_grad=False)
            quantized.eval().to(device)
            weight = quantized.weight
            packed = (weight.dtype == torch.int8 and getattr(weight, "SCB", None) is not None
                      if gpu_format == "int8" else getattr(weight, "bnb_quantized", False))
            if not weight.is_cuda or not packed:
                raise RuntimeError(f"A {gpu_format.upper()} weight was not packed on CUDA.")
            setattr(parent, name, quantized)


def load_hybrid(torch, requested_layers, headroom_mib, gpu_format):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this WSL session. This run will not fall back to CPU.")
    device = torch.device("cuda:0")
    free, total = torch.cuda.mem_get_info(device)
    gpu_name = torch.cuda.get_device_name(device)
    print(f"CUDA ready: {gpu_name}; {free / MIB:.0f} MiB free of {total / MIB:.0f} MiB.", flush=True)
    bnb = None
    if gpu_format in ("int8", "nf4"):
        try:
            import bitsandbytes as bnb
        except ImportError as exc:
            raise SystemExit(f"{gpu_format.upper()} needs bitsandbytes in the active virtual environment.") from exc
    try:
        snapshot = Path(snapshot_download(MODEL_ID, local_files_only=True, allow_patterns=["*.json", "*.safetensors", "*.txt"]))
    except OSError as exc:
        raise SystemExit(f"No cached {MODEL_ID} snapshot found: {exc}") from exc
    print(f"Staging cached {MODEL_ID} in system RAM before CUDA placement.", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.float32, device_map={"": "cpu"},
    ).eval().requires_grad_(False)
    if model.config.model_type != "qwen2" or model.device.type != "cpu":
        raise SystemExit("Expected the regular Qwen2 model with a CPU input embedding.")
    layers = model.model.layers
    head = model.get_output_embeddings()
    norm = model.model.norm

    def half_bytes(module):
        return sum(p.numel() * 2 for p in module.parameters())

    def block_bytes(block):
        size = half_bytes(block)
        if gpu_format != "fp16":
            for module in block.modules():
                if isinstance(module, torch.nn.Linear):
                    n = module.weight.numel()
                    # NF4 estimate includes packed scales. INT8 has a FP32 scale per row.
                    packed = n + 4 * module.out_features if gpu_format == "int8" else (3 * n + 4) // 5
                    size += packed - 2 * n
        return size

    free, total = torch.cuda.mem_get_info(device)
    budget = free - headroom_mib * MIB - half_bytes(norm)
    sizes = [block_bytes(block) for block in layers]
    gpu_count, head_on_gpu = choose_placement(sizes, budget, half_bytes(head), requested_layers, gpu_format)
    if not gpu_count or (requested_layers is not None and requested_layers > gpu_count):
        raise SystemExit(f"Only {free / MIB:.0f} MiB free; up to {gpu_count} GPU blocks fit the weight estimate. "
                         "Close GPU-heavy apps or request fewer --gpu-layers.")
    split = len(layers) - gpu_count
    if gpu_format in ("nf4", "int8") and requested_layers is None and gpu_count <= split:
        raise SystemExit(f"Only {gpu_count}/{len(layers)} blocks fit on CUDA with {free / MIB:.0f} MiB free. "
                         "Stop any other model run and free GPU memory before retrying.")
    print(f"Placing {gpu_count}/{len(layers)} blocks on CUDA with {gpu_format.upper()} weights ...", flush=True)

    def align_inputs(target, float_dtype):
        def move(value):
            if isinstance(value, torch.Tensor):
                return value.to(device=target, dtype=float_dtype if value.is_floating_point() else value.dtype)
            if isinstance(value, tuple):
                return tuple(move(item) for item in value)
            if isinstance(value, list):
                return [move(item) for item in value]
            if isinstance(value, dict):
                return {key: move(item) for key, item in value.items()}
            return value

        def hook(_module, args, kwargs):
            # KV cache entries should stay on the device of their own decoder block.
            return move(args), {key: value if key == "past_key_values" else move(value) for key, value in kwargs.items()}

        return hook

    torch.cuda.reset_peak_memory_stats(device)
    gpu_inputs = align_inputs(device, torch.float16)
    for seq, block in enumerate(layers[split:], start=1):
        if gpu_format == "int8":
            quantize_cuda_block(torch, bnb, block, device, gpu_format)
            block.input_layernorm.to(device, dtype=torch.float16)
            block.post_attention_layernorm.to(device, dtype=torch.float16)
            if any(p.device != device for p in block.parameters()):
                raise RuntimeError("An INT8 block still has parameters outside CUDA.")
        else:
            block.to(device, dtype=torch.float16)
            if bnb is not None:
                quantize_cuda_block(torch, bnb, block, device, gpu_format)
        block.register_forward_pre_hook(gpu_inputs, with_kwargs=True)
        if seq % 8 == 0 or seq == gpu_count:
            print(f"Placed {seq}/{gpu_count} CUDA blocks; {torch.cuda.memory_allocated(device) / MIB:.0f} MiB allocated.", flush=True)
    norm.to(device, dtype=torch.float16)
    if head_on_gpu:
        # Qwen ties the input embedding and output head; copy the head so the
        # original FP32 embedding stays on the CPU. The weights are frozen.
        head.weight = torch.nn.Parameter(head.weight.detach().half().to(device), requires_grad=False)
        if head.bias is not None:
            head.bias = torch.nn.Parameter(head.bias.detach().half().to(device), requires_grad=False)
    else:
        head.register_forward_pre_hook(align_inputs("cpu", torch.float32), with_kwargs=True)

    observed = {}

    def observe(block_id):
        def hook(module, _args, output):
            if str(block_id) not in observed:
                observed[str(block_id)] = {
                    "device": str(output.device), "dtype": str(output.dtype),
                    "weight_device": str(module.weight.device), "weight_dtype": str(module.weight.dtype),
                    "packed_nf4": bool(getattr(module.weight, "bnb_quantized", False)),
                }
        return hook

    layers[0].mlp.gate_proj.register_forward_hook(observe(0))
    layers[split].mlp.gate_proj.register_forward_hook(observe(split))
    placement = {
        "gpu": gpu_name, "cpu_layers_fp32": split, "gpu_layers": gpu_count, "gpu_weight_format": gpu_format,
        "gpu_free_before_placement_mib": round(free / MIB, 1), "gpu_total_mib": round(total / MIB, 1),
        "output_head": str(head.weight.device), "observed_mlp_projections": observed,
    }
    print(f"{split} blocks on CPU (FP32), {gpu_count} blocks on {gpu_name} ({gpu_format.upper()}); "
          f"output head: {placement['output_head']}.", flush=True)
    return model, tokenizer, snapshot.name, placement


def generate_reply(model, tokenizer, context, max_new_tokens):
    prompt = tokenizer.apply_chat_template(messages_for(context), tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    generated = model.generate(
        **inputs, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True,
        cache_implementation="dynamic", pad_token_id=tokenizer.pad_token_id,
    )
    return generated[0, inputs.input_ids.shape[1]:]


def verify_cuda(torch, model, tokenizer, context, placement):
    print("Checking CPU and CUDA execution with a short decode ...", flush=True)
    with torch.inference_mode():
        tokens = generate_reply(model, tokenizer, context, max_new_tokens=2)
    torch.cuda.synchronize()
    split = placement["cpu_layers_fp32"]
    observed = placement["observed_mlp_projections"]
    cpu = observed.get("0", {})
    gpu = observed.get(str(split), {})
    gpu_format = placement["gpu_weight_format"]
    if (cpu.get("device") != "cpu" or cpu.get("weight_device") != "cpu"
            or gpu.get("device") != "cuda:0" or gpu.get("weight_device") != "cuda:0"
            or (gpu_format == "nf4" and not gpu.get("packed_nf4"))
            or (gpu_format == "int8" and gpu.get("weight_dtype") != "torch.int8")):
        raise RuntimeError(f"CPU/CUDA compute verification failed: {observed}")
    allocated = round(torch.cuda.memory_allocated(0) / MIB, 1)
    placement["smoke_test"] = {"generated_tokens": tokens.numel(), "pytorch_cuda_allocated_mib": allocated}
    print(f"CUDA compute verified: block 0 projection ran on CPU; block {split} projection ran on cuda:0. "
          f"Weight dtype: {gpu['weight_dtype']}. PyTorch CUDA tensors: {allocated:.1f} MiB.", flush=True)


def compare_nf4(report, reports_dir):
    match_fields = ("model", "model_revision", "adapter", "suite", "dataset_sha256",
                    "price_passage_sha256", "system_prompt_sha256", "generation")
    for path in sorted(reports_dir.glob(f"{report['suite']}-qwen25-3b-hybrid-nf4-*.json"), reverse=True):
        try:
            baseline = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not all(baseline.get(key) == report[key] for key in match_fields):
            continue
        older = {row["id"]: row for row in baseline["predictions"]}
        newer = {row["id"]: row for row in report["predictions"]}
        if older.keys() != newer.keys():
            continue
        fixed = [key for key in newer if not older[key]["pass"] and newer[key]["pass"]]
        regressed = [key for key in newer if older[key]["pass"] and not newer[key]["pass"]]
        persisting = [key for key in newer if not older[key]["pass"] and not newer[key]["pass"]]
        samples = [{"id": key, "nf4_plan": older[key]["raw_with_price_sheet"],
                    "new_plan": newer[key]["raw_with_price_sheet"]} for key in (regressed + persisting)[:2]]
        return {
            "baseline": path.name, "baseline_passed": baseline["summary"]["passed"],
            "fixed": len(fixed), "regressed": len(regressed), "still_failing": len(persisting),
            "fixed_ids": fixed, "regressed_ids": regressed, "sample_remaining_misses": samples,
        }
    return None


def run_suite(torch, name, prepared, model, tokenizer, revision, placement):
    rows = []
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        for case, request in prepared:
            raw = None
            if request.context is not None:
                generated = generate_reply(model, tokenizer, request.context, MAX_NEW_TOKENS)
                raw = tokenizer.decode(generated, skip_special_tokens=True)
            rows.append(grade(case, request, raw))
            if len(rows) % 10 == 0 or len(rows) == len(prepared):
                print(f"{name}: {len(rows)}/{len(prepared)} checked", flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    summary = {
        **stats(rows), "passed": sum(row["pass"] for row in rows),
        "failed_ids": [row["id"] for row in rows if not row["pass"]],
        "seconds": round(elapsed, 2),
        "peak_pytorch_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / MIB, 1),
        "peak_pytorch_cuda_reserved_mib": round(torch.cuda.max_memory_reserved() / MIB, 1),
    }
    cases_json = json.dumps([asdict(case) for case, _ in prepared], sort_keys=True).encode()
    report = {
        "model": MODEL_ID, "model_revision": revision, "adapter": None, "suite": name,
        "dataset_sha256": sha256(cases_json).hexdigest(), "price_passage_sha256": sha256(DATA.read_bytes()).hexdigest(),
        "system_prompt_sha256": sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "generation": {"batch_size": 1, "do_sample": False, "max_new_tokens": MAX_NEW_TOKENS},
        "placement": placement, "summary": summary, "predictions": rows,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = ROOT / "runs" / f"{name}-qwen25-3b-hybrid-{placement['gpu_weight_format']}-{stamp}.json"
    path.parent.mkdir(exist_ok=True)
    if placement["gpu_weight_format"] != "nf4":
        summary["paired_vs_nf4"] = compare_nf4(report, path.parent)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"suite": name, "placement": placement, **summary}, indent=2), flush=True)
    print(f"Saved: {path.relative_to(ROOT)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("fresh", "challenge", "both"), default="both")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check the reference answers without model weights or CUDA.")
    mode.add_argument("--smoke-only", action="store_true", help="Verify CPU and CUDA execution, then exit.")
    parser.add_argument("--gpu-format", choices=("int8", "nf4", "fp16"), default="int8", help="Weight format for CUDA blocks.")
    parser.add_argument("--gpu-layers", type=int, help="Set GPU block count; defaults to an estimate from free VRAM.")
    parser.add_argument("--headroom-mib", type=int, default=640, help="Reserve VRAM in the estimate for runtime tensors.")
    args = parser.parse_args()
    if (args.gpu_layers is not None and args.gpu_layers < 1) or args.headroom_mib < 0:
        parser.error("GPU block count must be positive and headroom cannot be negative.")

    index = PriceIndex.load(DATA)
    fresh = [Case(**row) for row in json.loads(FRESH_FILE.read_text(encoding="utf-8"))]
    challenge = list(challenge_cases())
    fresh_questions = {case.question for case in fresh}
    challenge_questions = {case.question for case in challenge}
    if len(challenge_questions) != len(challenge) or fresh_questions & challenge_questions:
        raise SystemExit("The new challenge questions must be distinct from each other and the fresh suite.")
    selected = {"fresh": fresh, "challenge": challenge}
    suites = {name: prepare_suite(name, cases, index) for name, cases in selected.items()
              if args.suite in ("both", name)}
    if args.check:
        return

    import torch

    try:
        model, tokenizer, revision, placement = load_hybrid(torch, args.gpu_layers, args.headroom_mib, args.gpu_format)
        context = next(request.context for prepared in suites.values() for _, request in prepared if request.context is not None)
        verify_cuda(torch, model, tokenizer, context, placement)
        if not args.smoke_only:
            for name, prepared in suites.items():
                run_suite(torch, name, prepared, model, tokenizer, revision, placement)
    except torch.cuda.OutOfMemoryError as exc:
        raise SystemExit(f"CUDA ran out of memory. Close other GPU apps or retry with fewer --gpu-layers.\n{exc}") from exc


if __name__ == "__main__":
    main()
