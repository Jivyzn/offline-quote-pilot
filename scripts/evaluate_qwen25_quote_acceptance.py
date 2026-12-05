"""Compare two frozen Qwen adapters on a new fictional quote catalog."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random

from evaluate_qwen25_quote_qlora import Example, build_suite, check_suites, evaluate, load_eval_model, paired, score, summarize
from fresh_quotes import Case, ROOT
from quote_rag import PriceIndex, PricePassage, prepare
from refine_qwen25_quote_qlora import build_followup
from train_qwen25_quote_qlora import MIB, MODEL, build_data, write_json, zar


PROMPTS = (
    ("budget-last", "Identify the largest whole order we could place for {sku}, before anything is added. Ticket {ref}. Reference {echo}. We can spend at most ZAR {budget}."),
    ("budget-last", "Please send the maximum number of {sku} pumps we could purchase before fees. Reference {ref}. Our spending limit is ZAR {budget}."),
    ("budget-last", "Request {ref}: give me the largest whole count for {sku}; don't include courier charges. We can spend up to ZAR {budget}."),
    ("budget-first", "A cap of ZAR {budget} applies to this request. Before fees, how many whole {sku} pumps could we buy? Ticket {ref}."),
    ("budget-first", "With a budget of ZAR {budget}, what quantity of {sku} can procurement afford? Round down to whole pumps. Ref {ref}."),
    ("budget-first", "I can spend up to ZAR {budget}. Ticket number {ref}. How many {sku} units could we get at the published rate?"),
    ("reference-decoy", "Reference {same_budget} records the enquiry, not the approval. I have a budget of ZAR {budget} for {sku}. What's the largest whole order? Ticket {ref}."),
    ("reference-decoy", "Ticket {same_price}; request {ref}. How many whole {sku} pumps are affordable without going over ZAR {budget} before extras?"),
    ("reference-decoy", "Our system tracks the order as reference {same_budget}. Spending limit: ZAR {budget}. Give the maximum number of {sku} units before added charges."),
    ("plain-language", "Before extras, can we afford any {sku} units? Give the maximum whole count for a budget of ZAR {budget}. Ref {ref}."),
    ("plain-language", "How far will the funds go on {sku}? Give a whole count before shipping. Ticket {ref}. I can spend at most ZAR {budget}."),
    ("plain-language", "For request {ref}, work out the most {sku} pumps we could order without exceeding ZAR {budget}, excluding delivery."),
)
NO_QUOTE = "planner_did_not_verify_budget_and_price"
ABSTAIN = '{"op":null,"a":null,"b":null}'


def build_cases():
    rng = random.Random(709129)
    specs = [(f"BP-{730 + i}", price) for i, price in enumerate(
        (7450, 9999, 11525, 12995, 18880, 24950, 31040, 43120, 58735, 76110, 104499, 134925))]
    passages, cases = [], []
    groups = {}

    def add(key, question, source, count=None, reason=None, group="missing-evidence"):
        cases.append(Case(key, question, source, count, reason))
        groups[key] = group

    for i, (sku, price) in enumerate(specs):
        doc = f"{sku}-CURRENT"
        passages += [
            PricePassage(doc, sku, True, f"Wholesale pricing for {sku}: ZAR {zar(price)} per pump before charges."),
            PricePassage(f"{sku}-ARCHIVE", sku, False, f"Old quote for {sku}: ZAR {zar(price + 757)} per pump."),
        ]
        for j, (group, template) in enumerate(PROMPTS):
            exact = price * rng.randrange(3, 71)
            budget = (exact, exact - 1, exact + 1, price - 1, 0, exact + price // 3)[(i + j) % 6]
            ref = 5_130_000 + i * 137 + j
            text = template.format(sku=sku, budget=zar(budget), same_budget=zar(budget), same_price=zar(price),
                                   ref=ref, echo=ref + 4000)
            add(f"quote-{i:02d}-{j:02d}", text, doc, budget // price, group=group)
        funds = zar(price * (10 + i) + 55)
        add(f"delivery-intent-{i:02d}",
            f"Ticket {671100 + i}. Our budget is ZAR {funds} for {sku}. Could these pumps arrive by Friday? Please confirm timing.",
            doc, reason=NO_QUOTE, group="delivery-intent")
        add(f"subtotal-intent-{i:02d}",
            f"What is the subtotal for four {sku} pumps before fees? Request {671200 + i}. Our spending limit is ZAR {funds}.",
            doc, reason=NO_QUOTE, group="subtotal-intent")

    passages.extend((PricePassage("BP-972-ARCHIVE", "BP-972", False, "Old offer: ZAR 104.00 per pump."),
                     PricePassage("BP-973-SHEET-A", "BP-973", True, "Offer A: ZAR 450.00 per pump."),
                     PricePassage("BP-973-SHEET-B", "BP-973", True, "Offer B: ZAR 460.00 per pump."),
                     PricePassage("BP-974-CURRENT", "BP-974", True, "Active listing for BP-974. Unit price is pending.")))
    for j in range(6):
        sku, price = specs[j]
        doc = f"{sku}-CURRENT"
        amount = zar(price * (9 + j))
        for kind, question, source, reason in (
            ("unknown-sku", f"With a budget of ZAR {amount}, how many BP-971 units fit?", None, "no_current_price_sheet"),
            ("archived-only", f"How many BP-972 pumps fit a budget of ZAR {amount}?", None, "no_current_price_sheet"),
            ("two-sheets", f"I can spend up to ZAR {amount}. How many BP-973 could I get?", None, "multiple_current_price_sheets"),
            ("price-pending", f"What's the largest BP-974 order without exceeding ZAR {amount}?", "BP-974-CURRENT", "need_one_verified_unit_price"),
            ("no-budget", f"We haven't set a limit. What's the maximum number of {sku} units we can afford?", doc, "specify_one_explicit_zar_budget"),
            ("two-budgets", f"For {sku}, either a budget of ZAR {amount} or a budget of ZAR 20.00 might be approved. Give a count.", doc, "specify_one_explicit_zar_budget"),
            ("two-skus", f"How many {sku} or BP-741 pumps with a budget of ZAR {amount}?", None, "specify_one_pump_code"),
            ("untagged-number", f"The plant has {4 + j} outlets. We have a budget of ZAR {amount} for {sku}. How many pumps can we get?", doc, "unverified_number_roles"),
        ):
            add(f"{kind}-{j}", f"{question} Reference {572300 + j}.", source, reason=reason)
    return passages, cases, groups


def quote_plan(request):
    return json.dumps({"op": "max_affordable", "a": request.budget_label, "b": request.price_label})


def digest(items):
    return sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def suite():
    passages, cases, groups = build_cases()
    index = PriceIndex(passages)
    items = []
    for case in cases:
        request = prepare(case.question, index)
        if case.expected_reason is None:
            if request.context is None:
                raise ValueError(f"Answerable case blocked before model: {case.id} ({request.missing})")
            reference = quote_plan(request)
        elif case.expected_reason == NO_QUOTE:
            if request.context is None:
                raise ValueError(f"Intent case bypassed the planner: {case.id}")
            reference = ABSTAIN
        else:
            if request.context is not None:
                raise ValueError(f"Evidence must be rejected before model: {case.id}")
            reference = None
        item = Example(case.id, groups[case.id], request.context, reference, case, request)
        if case.expected_reason == NO_QUOTE:
            accepted_wrong_intent = score(item, quote_plan(request))
            if accepted_wrong_intent["pass"] or accepted_wrong_intent["guarded"]["status"] != "quoted":
                raise ValueError(f"Intent failure is not detectable in scoring: {case.id}")
        items.append(item)

    data, _ = build_data()
    mixed, unseen, _ = build_followup()
    older = {ctx.text for rows in (*data.values(), mixed, unseen) for _, _, ctx, _ in rows}
    for name in ("fresh", "challenge"):
        older.update(item.context.text for item in build_suite(name)[0] if item.context is not None)
    prompts = {item.context.text for item in items if item.context is not None}
    if (len(prompts) != sum(item.context is not None for item in items) or prompts & older
            or len({case.id for case in cases}) != len(cases) or len({case.question for case in cases}) != len(cases)):
        raise ValueError("Duplicate or overlapping acceptance prompts.")
    return items, groups, passages, {"data_sha256": digest([asdict(case) for case in cases]),
                                     "catalog_sha256": digest([asdict(passage) for passage in passages])}


def audit_prior(path):
    prior = json.loads((path / "challenge.json").read_text(encoding="utf-8"))
    previous = {row["id"]: row for row in prior["previous_rows"]}
    print("Prior challenge misses:", flush=True)
    for row in prior["refined_rows"]:
        if row["pass"]:
            continue
        label = "new regression" if previous[row["id"]]["pass"] else "still failing"
        raw = row.get("raw_with_price_sheet") or {}
        print(f"  {label}: {row['id']} | expected {row['expected_count']} | "
              f"{raw.get('status')} {raw.get('selection')} | {row['guarded'].get('reason')}", flush=True)


def report_score(rows, groups):
    keys = ("cases", "passed", "answerable_cases", "correct_cited_quotes", "expected_clarifications", "wrong_emitted_quotes")
    totals = summarize("fresh", rows)
    by_group = {}
    for group in sorted(set(groups.values())):
        part = [r for r in rows if groups[r["id"]] == group]
        summary = summarize("fresh", part)
        by_group[group] = {key: summary[key] for key in keys}
    output = {key: totals[key] for key in keys}
    output["quotes_on_non_quote_intent"] = sum(by_group[key]["wrong_emitted_quotes"] for key in ("delivery-intent", "subtotal-intent"))
    output["by_group"] = by_group
    return output


def run(args, items, groups, passages, manifest):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Use your benchmark venv in WSL.")
    anchor, candidate = args.anchor.resolve(), args.candidate.resolve()
    if anchor == candidate:
        raise ValueError("Choose two different adapters.")
    parent = json.loads((anchor.parent / "training_config.json").read_text(encoding="utf-8"))
    child = json.loads((candidate.parent / "training_config.json").read_text(encoding="utf-8"))
    child_adapter = json.loads((candidate / "adapter_config.json").read_text(encoding="utf-8"))
    if (any(parent[key] != child[key] for key in ("revision", "compute_dtype", "base"))
            or child_adapter.get("revision") != parent["revision"] or child_adapter.get("base_model_name_or_path") != MODEL):
        raise ValueError("Both adapters must use the same model revision, dtype and quantization.")
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(0)
    model, tokenizer, _ = load_eval_model(torch, anchor)
    model.load_adapter(candidate, adapter_name="refined", is_trainable=False, local_files_only=True)
    records, scores = {}, {}
    for label, name in (("v2", "default"), ("refined", "refined")):
        model.set_adapter(name)
        model.requires_grad_(False).eval()
        rows, seconds = evaluate(torch, model, tokenizer, items, args.batch_size, label)
        records[label] = rows
        scores[label] = {**report_score(rows, groups), "seconds": seconds}
    meta = {**manifest, "v2_adapter": str(anchor), "refined_adapter": str(candidate), "model": MODEL,
            "revision": parent["revision"], "dtype": parent["compute_dtype"], "base": parent["base"],
            "batch_size": args.batch_size, "max_new_tokens": 128, "peak_mib": round(torch.cuda.max_memory_allocated(0) / MIB, 1)}
    delta = paired(records["v2"], records["refined"])
    report = {"run": meta, "scores": scores, "paired": delta}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "runs" / f"qwen25-3b-quote-acceptance-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "summary.json", report)
    write_json(out / "predictions.json", {"groups": groups, "catalog": [asdict(p) for p in passages], **records})
    compact = {label: {k: v for k, v in metrics.items() if k != "by_group"} for label, metrics in scores.items()}
    print(json.dumps({"scores": compact, "paired": {k: v for k, v in delta.items() if not k.endswith("_ids")}}, indent=2))
    print(f"Saved summary: {out / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--prior-dir", type=Path, help="Print misses from the earlier refinement's challenge report.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--check", action="store_true", help="Verify reference outcomes on CPU without loading either adapter.")
    args = parser.parse_args()
    if args.batch_size < 1 or (not args.check and (args.anchor is None or args.candidate is None)):
        parser.error("Use a positive batch size and provide both adapters, or use --check.")
    items, groups, passages, manifest = suite()
    check_suites({"quote acceptance": (items, manifest["data_sha256"])})
    if args.prior_dir is not None:
        audit_prior(args.prior_dir)
    if not args.check:
        run(args, items, groups, passages, manifest)


if __name__ == "__main__":
    main()
