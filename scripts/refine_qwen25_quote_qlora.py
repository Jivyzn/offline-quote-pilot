"""Refine the saved Qwen quote adapter and compare it with its parent."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import random

from evaluate_qwen25_quote_qlora import (
    Example, build_suite, check_suites, evaluate, latest_adapter, load_eval_model, paired, summarize,
)
from indexed_plan import execute_selection, mark_question
from quote_rag import PriceIndex, PricePassage, apply_plan, prepare
from train_qwen25_quote_qlora import MIB, ROOT, build_data, choose_labels, compact_plan, train, write_json, zar


PREFIX = "qwen25-3b-refined"
PLANS = {
    "max_affordable": ("max_affordable", "budget", "price"),
    "total_cost": ("total_cost", "qty", "price"),
    "remaining_items": ("remaining_items", "qty", "delivered"),
    "min_pumps": ("min_pumps", "need", "rate"),
    "flow_per_hour": ("flow_per_hour", "rate", None),
    "abstain": (None, None, None),
}
TRAIN = {
    "max_affordable": (
        "Give the biggest whole order of {sku} before fees. Request {ref}; ticket {copy}. I can spend at most ZAR {budget}.",
        "Ticket {ref}. Return the whole quantity of {sku} we can afford before any extras. Reference {copy}. My spending limit is ZAR {budget}.",
    ),
    "total_cost": (
        "Give the cost of the order of {sku} before fees. Request {ref}; ticket {copy}. We already know we need {qty} pumps.",
        "Ticket {ref}. Return the subtotal in ZAR for {sku} before any extras. Reference {copy}. Our order is for {qty} pumps.",
    ),
    "remaining_items": (
        "Ref {ref}. We ordered {qty} pumps; {delivered} arrived. What count is still due?",
        "We've taken receipt of {delivered} units. Ticket {ref}. Our order was for {qty} units. How many are still outstanding?",
    ),
    "min_pumps": (
        "Each pump supplies {rate} L/min. Ref {ref}. The system needs at least {need} L/min. What's the smallest whole pump count?",
        "To reach {need} litres a minute, how many pumps do we need at minimum? Ticket {ref}. A single pump supplies {rate} L/min.",
    ),
    "flow_per_hour": (
        "Ref {ref}. The existing system gives {rate} litres per minute. Convert that rate to litres per hour.",
        "The outlet runs at {rate} L/min. Ticket {ref} is for the log. What is its hourly throughput in litres?",
    ),
    "abstain": (
        "Ticket {ref}. Our budget is ZAR {budget}, but no unit price has been supplied. How many pumps can we afford?",
        "We need {need} litres a minute. The per-pump output is unavailable. What is the minimum pump count? Ref {ref}.",
    ),
}
UNSEEN = {
    "max_affordable": (
        "Before extras, give the largest quantity we could buy of {sku}. Reference {ref}. Put ticket {copy} on it. We can spend up to ZAR {budget}.",
        "Can purchasing stretch this allocation to a larger whole order of {sku}? Give the maximum count. Ticket {copy}; reference {ref}. We set a cap of ZAR {budget}.",
    ),
    "total_cost": (
        "Before extras, give the amount owed for this order of {sku}. Reference {ref}. Put ticket {copy} on it. The purchased quantity is {qty}.",
        "Purchase has already decided on {sku}. Give the subtotal, excluding extras. Ticket {copy}; reference {ref}. Put {qty} pumps on the order.",
    ),
    "remaining_items": (
        "The buyer signed for {delivered} pumps on ticket {ref}. A total of {qty} units were on order. What's the undelivered balance in pumps?",
        "Procurement committed to {qty} units, ticket {ref}. The signed receipt confirms {delivered}. What quantity still needs to arrive?",
    ),
    "min_pumps": (
        "We must supply no less than {need} L/min. Order reference {ref}; vendor specification is {rate} L/min for one pump. What is the least number of pumps to install?",
        "One pump yields {rate} litres a minute. The target for the line is {need} litres a minute. For request {ref}, determine the minimum integer count that meets it.",
    ),
    "flow_per_hour": (
        "The combined meter already reads {rate} litres each minute. Put its equivalent in litres per hour in request {ref}.",
        "On worksheet {ref} the reading is {rate} L/min. Express that same reading as litres in sixty minutes.",
    ),
    "abstain": (
        "We ordered {qty} units under ticket {ref}. The received quantity was not recorded. What's the delivered shortfall?",
        "Order reference {ref} is for {qty} pumps. When will they arrive? The dispatch notice gives no delivery date.",
    ),
}


def verified_target(context, target, expected):
    result = execute_selection(target, context)
    if expected is None:
        ok = result.status == "abstained"
    elif result.status == "computed":
        payload = json.loads(result.answer, parse_float=Decimal)
        ok = (payload["answer"], payload["unit"]) == expected
    else:
        ok = False
    if not ok:
        raise ValueError(f"Reference plan {target} did not give {expected}: {context.text}")


def role_examples(*, training):
    recipes = TRAIN if training else UNSEEN
    rng = random.Random(5059 if training else 6173)
    prefix = "focused" if training else "unseen"
    sku_base = 501 if training else 601
    price_template = ("{sku} base rate: ZAR {price} per pump before extras." if training else
                      "The supplier lists {sku} at ZAR {price} per pump; delivery is extra.")
    for j in range(48 if training else 24):
        qty, price = rng.randrange(12, 1601), rng.randrange(7_001, 159_999)
        delivered, need, rate = rng.randrange(qty + 1), rng.randrange(80, 3333), rng.randrange(18, 350)
        ref = rng.randrange(1_600_000, 2_700_000)
        sku = f"BP-{sku_base + j}"
        # The cost and affordability examples share the same underlying numbers.
        # One input describes the number as a count, the other as a currency limit.
        values = {"qty": f"{qty:,}", "budget": zar(qty * 100), "price": zar(price),
                  "copy": f"{qty:,}", "sku": sku, "ref": ref, "delivered": delivered, "need": need, "rate": rate}
        expected = {"max_affordable": (qty * 100 // price, "pumps"),
                    "total_cost": (Decimal(qty * price) / 100, "ZAR"),
                    "remaining_items": (qty - delivered, "items"),
                    "min_pumps": ((need + rate - 1) // rate, "pumps"),
                    "flow_per_hour": (rate * 60, "L/hour"), "abstain": None}
        doc = PricePassage(f"{prefix}-price-{j:03d}", sku, True, price_template.format(**values))
        for kind, templates in recipes.items():
            template = templates[j % len(templates)]
            question = template.format(**values)
            has_price = kind in ("max_affordable", "total_cost")
            pattern = f"{template}\n\nCurrent price sheet:\n{price_template}" if has_price else template
            target = compact_plan(choose_labels(pattern, *PLANS[kind]))
            context = mark_question(pattern.format(**values))
            if kind == "max_affordable":
                request = prepare(question, PriceIndex([doc]))
                if request.context is None:
                    raise ValueError(f"Quote gate rejected a source-backed example: {request.missing}.")
                context = request.context
                quote = apply_plan(request, target)
                if quote["status"] != "quoted" or quote["answer"] != expected[kind][0] or quote["sources"] != [doc.id]:
                    raise ValueError(f"Quote gate rejected verified plan {target}: {question}")
            verified_target(context, target, expected[kind])
            yield f"{prefix}-{kind}-{j:03d}", kind, context, target


def fingerprint(rows):
    payload = json.dumps([(key, kind, ctx.text, target) for key, kind, ctx, target in rows]).encode()
    return {"examples": len(rows), "sha256": sha256(payload).hexdigest(), "by_kind": dict(Counter(row[1] for row in rows))}


def build_followup():
    original, manifest = build_data()
    grouped = defaultdict(list)
    for row in original["train"]:
        grouped[row[1]].append(row)
    rng = random.Random(2201)
    replay = [row for kind in sorted(grouped) for row in rng.sample(grouped[kind], 16)]
    focused = list(role_examples(training=True))
    unseen = list(role_examples(training=False))
    mixed = replay + focused
    seen = {row[2].text for row in mixed}
    original_train = {row[2].text for row in original["train"]}
    held_out = {row[2].text for row in original["validation"] + unseen}
    if (len(seen) != len(mixed) or len(held_out) != len(original["validation"]) + len(unseen)
            or (seen | original_train) & held_out):
        raise ValueError("Duplicate or overlapping training and held-out examples.")
    return mixed, unseen, {**manifest, "train": fingerprint(mixed), "replay": fingerprint(replay),
                           "focused": fingerprint(focused), "unseen": fingerprint(unseen)}


def evaluation_suites(unseen, digest, training):
    suites = {name: build_suite(name) for name in ("validation", "fresh", "challenge")}
    prior_prompts = {item.context.text for items, _ in suites.values() for item in items if item.context is not None}
    if prior_prompts & {context.text for _, _, context, _ in unseen}:
        raise ValueError("The unseen examples overlap with an existing suite.")
    suites["unseen"] = ([Example(key, kind, context, target) for key, kind, context, target in unseen], digest)
    train_prompts = {row[2].text for row in training}
    for name, (examples, _) in suites.items():
        if any(item.context is not None and item.context.text in train_prompts for item in examples):
            raise ValueError(f"Training and {name} overlap.")
    return suites


def latest_refined(anchor):
    for path in sorted((ROOT / "runs").glob(f"{PREFIX}-*/training_summary.json"), reverse=True):
        report = json.loads(path.read_text(encoding="utf-8"))
        config = json.loads((path.parent / "training_config.json").read_text(encoding="utf-8"))
        adapter = path.parent / "adapter"
        if (report.get("status") == "complete" and config.get("start_adapter") == str(anchor)
                and (adapter / "adapter_model.safetensors").is_file()):
            return adapter.resolve()
    raise SystemExit(f"No completed refinement starting from {anchor}.")


def compare(args, anchor, candidate, suites):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Use your benchmark venv in WSL.")
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(0)
    model, tokenizer, parent_config = load_eval_model(torch, anchor)
    config = json.loads((candidate.parent / "training_config.json").read_text(encoding="utf-8"))
    adapter_config = json.loads((candidate / "adapter_config.json").read_text(encoding="utf-8"))
    if any(config[key] != parent_config[key] for key in ("revision", "compute_dtype", "base")):
        raise ValueError("The adapters do not use the same Qwen checkpoint, dtype, and quantization.")
    if config.get("start_adapter") != str(anchor) or adapter_config.get("revision") != config["revision"]:
        raise ValueError("The candidate is not a refinement of this starting adapter.")
    for name in ("validation", "unseen"):
        if config["dataset"][name]["sha256"] != suites[name][1]:
            raise ValueError(f"The {name} split changed after training.")
    model.load_adapter(candidate, adapter_name="refined", is_trainable=False, local_files_only=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "runs" / f"{PREFIX}-eval-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    metadata = {"anchor": str(anchor), "candidate": str(candidate), "revision": config["revision"],
                "compute_dtype": config["compute_dtype"], "weights": config["base"], "batch_size": args.batch_size}
    summary = {}
    for name, (examples, digest) in suites.items():
        results = {}
        records = {}
        score_kind = "validation" if name == "unseen" else name
        for label, adapter_name in (("previous", "default"), ("refined", "refined")):
            model.set_adapter(adapter_name)
            model.requires_grad_(False).eval()
            rows, seconds = evaluate(torch, model, tokenizer, examples, args.batch_size, f"{name} {label}")
            results[label] = {**summarize(score_kind, rows), "seconds": seconds}
            records[label] = rows
        delta = paired(records["previous"], records["refined"])
        write_json(out / f"{name}.json", {"run": metadata, "dataset_sha256": digest, "scores": results,
                   "paired": delta, "previous_rows": records["previous"], "refined_rows": records["refined"]})
        entry = {"cases": len(examples), "previous_passed": results["previous"]["passed"],
                 "refined_passed": results["refined"]["passed"], "fixed": delta["fixed"],
                 "regressed": delta["regressed"], "both_failed": delta["both_failed"]}
        fields = ("correct_operations", "correct_final_answers", "by_group") if score_kind == "validation" else (
            "correct_cited_quotes", "answerable_cases", "expected_clarifications", "wrong_emitted_quotes")
        for key in fields:
            entry[key] = {label: result[key] for label, result in results.items()}
        summary[name] = entry
        print(f"{name}: {entry['previous_passed']}/{len(examples)} -> {entry['refined_passed']}/{len(examples)}; "
              f"{delta['fixed']} fixed, {delta['regressed']} regressed.", flush=True)
    report = {"run": metadata, "suites": summary}
    write_json(out / "summary.json", report)
    # Keep the terminal output compact; the file includes all per-group and per-case results.
    compact = {name: {k: v for k, v in suite.items() if k != "by_group"} for name, suite in summary.items()}
    print(json.dumps({"suites": compact}, indent=2), flush=True)
    print(f"Saved summary: {out / 'summary.json'}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("check", "train", "compare"))
    cli.add_argument("--anchor", type=Path, help="Starting adapter directory, defaults to the latest 180-update adapter.")
    cli.add_argument("--candidate", type=Path, help="Refinement to compare, defaults to the latest completed run for this anchor.")
    cli.add_argument("--steps", type=int, default=120)
    cli.add_argument("--accum", type=int, default=4)
    cli.add_argument("--lr", type=float, default=3e-5)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--batch-size", type=int, default=4)
    args = cli.parse_args()
    if min(args.steps, args.accum, args.batch_size) < 1 or not 0 < args.lr < 1:
        cli.error("Require positive steps, accumulation, and batch size, and a learning rate between zero and one.")
    mixed, unseen, manifest = build_followup()
    suites = evaluation_suites(unseen, manifest["unseen"]["sha256"], mixed)
    print(f"Verified {len(mixed)} training examples ({manifest['focused']['examples']} new, "
          f"{manifest['replay']['examples']} replay); {len(unseen)} unseen planner examples.", flush=True)
    check_suites(suites)
    if args.action == "check":
        return
    anchor = (args.anchor or latest_adapter(180)).resolve()
    if args.action == "train":
        train(args, mixed, manifest, start_adapter=anchor, run_prefix=PREFIX)
        return
    candidate = args.candidate.resolve() if args.candidate else latest_refined(anchor)
    compare(args, anchor, candidate, suites)


if __name__ == "__main__":
    main()
