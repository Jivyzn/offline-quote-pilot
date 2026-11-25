"""Compare the frozen planner with and without retrieved prices; audit the quote guard."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time

from quote_rag import ROOT, PriceIndex, apply_plan, guarded_quote, prepare
from indexed_plan import execute_selection
from evaluate_planner import IndexedQwenPlanner

DATA = ROOT / "price_passages.jsonl"
DEFAULT_ADAPTER = ROOT.parent / "lab07" / "outputs" / "role-balanced" / "adapter"
# An evaluation key, independent of document retrieval and prompt construction.
PRICE_CENTS = (10600, 8750, 11265, 17990, 20525, 24900, 31075, 39999, 42640, 51280, 70550, 112500)
QUESTIONS = (
    "Ticket {ref}. Can we order some {sku} pumps with a budget of ZAR {amount}? Give the maximum whole count before extras.",
    "How many whole {sku} pumps can I buy without going over ZAR {amount}, before any fees? Order reference {ref}.",
    "I can spend at most ZAR {amount}. Request ref {ref}. What is the most {sku} pumps I can buy before extras?",
    "Give the most whole {sku} pumps I can afford before charges. Spending limit: ZAR {amount}. Ticket {ref}.",
    "Request {ref} is for {sku} pumps. How many can we get without exceeding ZAR {amount}, leaving extras out?",
    "We can spend up to ZAR {amount} on {sku} units. Keep reference {ref} separate. How many whole pumps fit before extras?",
)
CLARIFICATIONS = (
    ("How many BP-801 pumps with a budget of ZAR 1,980? Ref {ref}.", None, "no_current_price_sheet"),
    ("How many BP-900 pumps with a budget of ZAR 1,980? Ref {ref}.", None, "no_current_price_sheet"),
    ("How many BP-802 pumps with a budget of ZAR 1,980? Ref {ref}.", None, "multiple_current_price_sheets"),
    ("How many BP-803 pumps with a budget of ZAR 1,980? Ref {ref}.", "BP-803-CURRENT", "need_one_verified_unit_price"),
    ("How many BP-101 pumps can I buy? The budget isn't decided. Ref {ref}.", "BP-101-CURRENT", "specify_one_explicit_zar_budget"),
    ("How many BP-101 pumps? My budget is ZAR 900 or 1,980. Ref {ref}.", "BP-101-CURRENT", "unverified_number_roles"),
    ("How many pumps can I buy with a budget of ZAR 1,980? Ref {ref}.", None, "specify_one_pump_code"),
    ("How many BP-101 or BP-102 pumps with a budget of ZAR 1,980? Ref {ref}.", None, "specify_one_pump_code"),
)


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    passage_id: str | None
    expected_count: int | None
    expected_reason: str | None = None


def cases():
    rng = random.Random(812)
    for i, price in enumerate(PRICE_CENTS, 101):
        sku = f"BP-{i}"
        for j in range(36):
            count = rng.randrange(1, 80)
            # Check exact multiples, one cent below a boundary, and budgets
            # below the price of one pump, as well as ordinary budgets.
            budget = (price * count, price * count - 1, rng.randrange(price),
                      price * count + rng.randrange(price))[j // 6 % 4]
            whole, cents = divmod(budget, 100)
            ref = (8_900_000 if j % 2 == 0 else 300) + i * 36 + j
            question = QUESTIONS[j % len(QUESTIONS)].format(ref=ref, sku=sku, amount=f"{whole:,}.{cents:02d}")
            yield Case(f"{sku}-{j + 1:02d}", question, sku + "-CURRENT", budget // price)
    for i, (pattern, passage, reason) in enumerate(CLARIFICATIONS):
        for j in range(6):
            yield Case(f"clarify-{i + 1:02d}-{j + 1:02d}", pattern.format(ref=310001 + i * 6 + j), passage, None, reason)


def raw_output(raw, marked):
    if raw is None:
        return None, None
    outcome = execute_selection(raw, marked)
    answer = json.loads(outcome.answer) if outcome.answer is not None else None
    return outcome, {"selection": raw, "status": outcome.status, "result": answer, "error": outcome.error}


def grade(case, request, after, before=None):
    outcome, unguarded = raw_output(after, request.context)
    _, no_source = raw_output(before, request.customer)
    result = guarded_quote(request, outcome)
    doc = request.passage.id if request.passage else None
    correct_quote = (result["status"] == "quoted" and type(result["answer"]) is int
                     and result["answer"] == case.expected_count and result["unit"] == "pumps"
                     and result["sources"] == [case.passage_id])
    correct_clarification = (case.expected_reason is not None and result["status"] == "needs_clarification"
                             and result["reason"] == case.expected_reason)
    return {
        "id": case.id, "question": case.question, "retrieved_passage": doc, "expected_passage": case.passage_id,
        "retrieval_correct": doc == case.passage_id, "expected_count": case.expected_count,
        "expected_clarification": case.expected_reason, "tagged_context": request.context.text if request.context else None,
        "without_price_sheet": no_source, "raw_with_price_sheet": unguarded, "guarded": result,
        "pass": (correct_quote or correct_clarification) and doc == case.passage_id,
    }


def stats(rows):
    ready = [row for row in rows if row["expected_clarification"] is None]
    missing = [row for row in rows if row["expected_clarification"] is not None]
    quote_outcomes = Counter(row["guarded"]["status"] for row in rows)
    baselines = [row["without_price_sheet"]["status"] for row in rows if row["without_price_sheet"] is not None]
    raw = [row for row in rows if row["raw_with_price_sheet"] is not None]
    wrong_raw = [row for row in raw if (result := row["raw_with_price_sheet"]["result"]) is not None
                 and (result["answer"] != row["expected_count"] or result["unit"] != "pumps")]
    return {
        "cases": len(rows), "correct_retrieval_or_no_match": sum(row["retrieval_correct"] for row in rows),
        "without_price_sheet_outcomes": dict(Counter(baselines)),
        "with_price_sheet_raw_outcomes": dict(Counter(row["raw_with_price_sheet"]["status"] for row in raw)),
        "raw_wrong_calculations": len(wrong_raw),
        "raw_wrong_calculations_blocked": sum(row["guarded"]["status"] != "quoted" for row in wrong_raw),
        "answerable_cases": len(ready), "correct_cited_quotes": sum(row["pass"] for row in ready),
        "clarification_cases": len(missing), "expected_clarifications": sum(row["pass"] for row in missing),
        "wrong_emitted_quotes": sum(row["guarded"]["status"] == "quoted" and not row["pass"] for row in rows),
        "guarded_outcomes": dict(quote_outcomes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--batch-size", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="CPU check with known correct selections; no model score.")
    mode.add_argument("--question", help="Try one question about the fictional price sheets.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    index = PriceIndex.load(DATA)
    if args.check:
        results = []
        for case in cases():
            request = prepare(case.question, index)
            plan = (None if request.missing else json.dumps(
                {"op": "max_affordable", "a": request.budget_label, "b": request.price_label}))
            results.append(grade(case, request, plan))
        print("CPU REFERENCE CHECK (no model used)\n" + json.dumps(stats(results), indent=2))
        if not all(row["pass"] for row in results):
            raise SystemExit("Reference check failed: " + str(next(row["id"] for row in results if not row["pass"])))
        return

    if args.question is not None:
        request = prepare(args.question, index)
        plan = None
        if not request.missing:
            if not args.adapter.is_dir():
                parser.error(f"Adapter directory not found: {args.adapter}")
            planner = IndexedQwenPlanner(args.model, args.adapter)
            plan = planner.plan([request.context])[0]
        print(json.dumps({"result": apply_plan(request, plan),
                          "retrieved_passage": vars(request.passage) if request.passage else None}, indent=2))
        return

    if not args.adapter.is_dir():
        parser.error(f"Adapter directory not found: {args.adapter}")
    prepared = [(case, prepare(case.question, index)) for case in cases()]
    directory = ROOT / "runs" / ("quote-rag-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    directory.mkdir(parents=True, exist_ok=False)
    print(f"Evaluating {len(prepared)} quote questions. Reports: {directory}", flush=True)
    planner = IndexedQwenPlanner(args.model, args.adapter)
    results = []
    start = time.perf_counter()
    with (directory / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for start_idx in range(0, len(prepared), args.batch_size):
            batch = prepared[start_idx:start_idx + args.batch_size]
            ready = [req for _, req in batch if req.context is not None]
            before = iter(planner.plan([req.customer for req in ready]) if ready else [])
            after = iter(planner.plan([req.context for req in ready]) if ready else [])
            for case, req in batch:
                row = grade(case, req, next(after), next(before)) if req.context is not None else grade(case, req, None)
                results.append(row)
                handle.write(json.dumps(row) + "\n")
            handle.flush()
            if len(results) == len(prepared) or start_idx == 0 or (start_idx // args.batch_size + 1) % 10 == 0:
                print(f"{len(results)}/{len(prepared)} complete", flush=True)
    metrics = {"model": args.model, "adapter": str(args.adapter),
               "price_passage_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
               "seconds": round(time.perf_counter() - start, 3), **stats(results)}
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("\nQUOTE RAG METRICS\n" + json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
