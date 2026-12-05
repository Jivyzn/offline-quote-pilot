"""Compare Qwen2.5-3B with its quote adapter disabled and enabled."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import time

from fresh_quotes import Case, DATA, PriceIndex, ROOT, grade, prepare, stats
from indexed_plan import execute_selection, messages_for
from train_qwen25_quote_qlora import MIB, MODEL, build_data, write_json


@dataclass(frozen=True)
class Example:
    id: str
    group: str
    context: object
    reference: str | None
    quote_case: Case | None = None
    quote_request: object = None


def build_suite(name):
    if name == "validation":
        data, manifest = build_data()
        return [Example(key, kind, context, target) for key, kind, context, target in data[name]], manifest[name]["sha256"]
    if name == "fresh":
        path = ROOT / "benchmarks/fresh-quotes-v1/cases.json"
        cases = [Case(**raw) for raw in json.loads(path.read_text(encoding="utf-8"))]
    else:
        from benchmark_qwen25_precision import challenge_cases
        cases = list(challenge_cases())
    index = PriceIndex.load(DATA)
    items = []
    for case in cases:
        request = prepare(case.question, index)
        reference = None if request.context is None else json.dumps({
            "op": "max_affordable", "a": request.budget_label, "b": request.price_label,
        })
        items.append(Example(case.id, case.expected_reason or "answerable", request.context,
                             reference, case, request))
    payload = [(case.id, case.question, case.passage_id, case.expected_count, case.expected_reason) for case in cases]
    digest = sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
    return items, digest


def calc_result(outcome):
    if outcome.status == "abstained":
        return (None, None)
    if outcome.status == "computed":
        payload = json.loads(outcome.answer, parse_float=Decimal)
        return (payload["answer"], payload["unit"])
    return None


def score(item, raw):
    if item.quote_case is not None:
        return grade(item.quote_case, item.quote_request, raw)
    result = execute_selection(raw, item.context)
    reference = execute_selection(item.reference, item.context)
    well_formed = result.status in ("computed", "abstained")
    return {"id": item.id, "group": item.group, "tagged_context": item.context.text, "response": raw,
            "expected_plan": reference.selection, "selected_plan": result.selection, "status": result.status,
            "pass": well_formed and result.selection == reference.selection,
            "operation_correct": result.selection is not None and result.selection.get("op") == reference.selection["op"],
            "final_answer_correct": well_formed and calc_result(result) == calc_result(reference)}


def summarize(name, rows):
    result = {"cases": len(rows), "passed": sum(row["pass"] for row in rows)}
    if name != "validation":
        return {**result, **stats(rows)}
    groups = {}
    for row in rows:
        group = groups.setdefault(row["group"], {"cases": 0, "exact_plans": 0})
        group["cases"] += 1
        group["exact_plans"] += row["pass"]
    return {**result, "correct_operations": sum(row["operation_correct"] for row in rows),
            "correct_final_answers": sum(row["final_answer_correct"] for row in rows),
            "raw_outcomes": dict(Counter(row["status"] for row in rows)), "by_group": groups}


def paired(base, adapter):
    if [row["id"] for row in base] != [row["id"] for row in adapter]:
        raise ValueError("Mismatched evaluation case IDs or order.")
    fixed = [old["id"] for old, new in zip(base, adapter) if not old["pass"] and new["pass"]]
    regressed = [old["id"] for old, new in zip(base, adapter) if old["pass"] and not new["pass"]]
    return {"fixed": len(fixed), "regressed": len(regressed),
            "both_passed": sum(a["pass"] and b["pass"] for a, b in zip(base, adapter)),
            "both_failed": sum(not a["pass"] and not b["pass"] for a, b in zip(base, adapter)),
            "fixed_ids": fixed, "regressed_ids": regressed}


def latest_adapter(min_updates):
    for summary in sorted((ROOT / "runs").glob("qwen25-3b-qlora-*/training_summary.json"), reverse=True):
        result = json.loads(summary.read_text(encoding="utf-8"))
        adapter = summary.parent / "adapter"
        if (result.get("status") == "complete" and result.get("completed_updates", 0) >= min_updates
                and (adapter / "adapter_model.safetensors").is_file()):
            return adapter
    raise SystemExit(f"No completed adapter with at least {min_updates} updates was found in runs/.")


def check_suites(suites):
    for name, (items, _) in suites.items():
        rows = [score(item, item.reference) for item in items]
        failed = [row["id"] for row in rows if not row["pass"]]
        if failed:
            raise ValueError(f"{name} reference scoring failed: {failed}")
        print(f"{name}: {len(rows)}/{len(rows)} reference answers pass the scorer.", flush=True)


def load_eval_model(torch, adapter):
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    adapter_config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    train_config = json.loads((adapter.parent / "training_config.json").read_text(encoding="utf-8"))
    revision = adapter_config.get("revision")
    if (adapter_config.get("base_model_name_or_path") != MODEL or not revision
            or train_config.get("revision") != revision or train_config.get("base") != "NF4 with nested quantization"):
        raise ValueError("Adapter and training config must identify the same Qwen checkpoint and NF4 settings.")
    dtypes = {"torch.bfloat16": torch.bfloat16, "torch.float16": torch.float16}
    dtype = dtypes[train_config["compute_dtype"]]
    snapshot = Path(snapshot_download(MODEL, revision=revision, local_files_only=True,
                                      allow_patterns=["*.json", "*.safetensors", "*.txt"]))
    if snapshot.name != revision:
        raise ValueError(f"Checkpoint mismatch: expected {revision}, loaded {snapshot.name}")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    base = AutoModelForCausalLM.from_pretrained(
        snapshot, dtype=dtype, local_files_only=True, device_map={"": 0},
        quantization_config=quant, attn_implementation="sdpa",
    )
    if not getattr(base, "is_loaded_in_4bit", False):
        raise RuntimeError("The base did not load in 4-bit mode.")
    return PeftModel.from_pretrained(base, adapter, local_files_only=True).eval(), tokenizer, train_config


def evaluate(torch, model, tokenizer, items, batch_size, label):
    rows = []
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            group = items[start:start + batch_size]
            prompts = [tokenizer.apply_chat_template(messages_for(item.context), tokenize=False,
                       add_generation_prompt=True) for item in group if item.context is not None]
            responses = iter(())
            if prompts:
                inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda:0")
                tokens = model.generate(**inputs, do_sample=False, max_new_tokens=128, use_cache=True,
                                        pad_token_id=tokenizer.pad_token_id)
                responses = iter(tokenizer.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True))
            rows.extend(score(item, next(responses) if item.context is not None else None) for item in group)
            if len(rows) % 40 == 0 or len(rows) == len(items):
                print(f"{label}: {len(rows)}/{len(items)}", flush=True)
    torch.cuda.synchronize()
    return rows, round(time.perf_counter() - started, 2)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--suite", choices=("validation", "fresh", "challenge", "all"), default="all")
    cli.add_argument("--adapter", type=Path, help="Path to an adapter; defaults to latest completed run.")
    cli.add_argument("--min-updates", type=int, default=1, help="Lower bound for selecting a run automatically.")
    cli.add_argument("--batch-size", type=int, default=4)
    cli.add_argument("--check", action="store_true", help="Score reference plans on CPU without loading a model.")
    args = cli.parse_args()
    if min(args.batch_size, args.min_updates) < 1:
        cli.error("Batch size and minimum updates must be positive.")
    names = ("validation", "fresh", "challenge") if args.suite == "all" else (args.suite,)
    suites = {name: build_suite(name) for name in names}
    check_suites(suites)
    if args.check:
        return

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Use your benchmark venv in WSL.")
    adapter = args.adapter.resolve() if args.adapter else latest_adapter(args.min_updates)
    print(f"Adapter: {adapter}", flush=True)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(0)
    model, tokenizer, train_config = load_eval_model(torch, adapter)
    if "validation" in suites and train_config["dataset"]["validation"]["sha256"] != suites["validation"][1]:
        raise ValueError("The validation split no longer matches the training manifest.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "runs" / f"qwen25-3b-qlora-eval-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    metadata = {"base_model": MODEL, "revision": train_config["revision"], "adapter": str(adapter),
                "compute_dtype": train_config["compute_dtype"], "weights": "NF4 with nested quantization",
                "batch_size": args.batch_size, "max_new_tokens": 128, "do_sample": False,
                "gpu": torch.cuda.get_device_name(0)}
    summary = {}
    for name, (items, digest) in suites.items():
        with model.disable_adapter():
            stock, stock_time = evaluate(torch, model, tokenizer, items, args.batch_size, f"{name} base")
        adapted, adapted_time = evaluate(torch, model, tokenizer, items, args.batch_size, f"{name} adapter")
        stock_score = {**summarize(name, stock), "seconds": stock_time}
        adapted_score = {**summarize(name, adapted), "seconds": adapted_time}
        delta = paired(stock, adapted)
        write_json(out / f"{name}.json", {"run": metadata, "dataset_sha256": digest, "base": stock_score,
                   "adapted": adapted_score, "paired": delta, "base_rows": stock, "adapted_rows": adapted})
        entry = {"cases": len(items), "base_passed": stock_score["passed"], "adapted_passed": adapted_score["passed"],
                 "fixed": delta["fixed"], "regressed": delta["regressed"], "both_failed": delta["both_failed"],
                 "base_seconds": stock_time, "adapted_seconds": adapted_time}
        tracked = ("correct_operations", "correct_final_answers") if name == "validation" else (
            "correct_cited_quotes", "answerable_cases", "expected_clarifications", "wrong_emitted_quotes")
        for field in tracked:
            entry[field] = {"base": stock_score[field], "adapted": adapted_score[field]}
        summary[name] = entry
        print(f"{name}: base {entry['base_passed']}/{len(items)}, adapter {entry['adapted_passed']}/{len(items)}; "
              f"{delta['fixed']} fixed, {delta['regressed']} regressed. Saved {out / (name + '.json')}", flush=True)
    result = {"run": metadata, "suites": summary,
              "peak_pytorch_cuda_allocated_mib": round(torch.cuda.max_memory_allocated(0) / MIB, 1),
              "peak_pytorch_cuda_reserved_mib": round(torch.cuda.max_memory_reserved(0) / MIB, 1)}
    write_json(out / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)
    print(f"Saved summary: {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
