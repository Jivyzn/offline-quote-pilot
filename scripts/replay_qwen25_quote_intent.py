"""Replay saved quote plans through a separate CPU-only intent experiment."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from evaluate_qwen25_quote_acceptance import NO_QUOTE, quote_plan, suite
from evaluate_qwen25_quote_qlora import build_suite
from fresh_quotes import Case, DATA, PriceIndex, ROOT, grade, stats
from quote_intent import intent_checked_quote, select_plan
from quote_rag import PricePassage, prepare
from train_qwen25_quote_qlora import write_json


def grade_variant(case, request, raw, use_saved_plan):
    planner = (lambda context: raw) if use_saved_plan else None
    chosen, intent = select_plan(case.question, request, planner)
    return {**grade(case, request, chosen), "intent_check": intent}


def check():
    fresh, groups, passages, _ = suite()
    for name, items in (("acceptance", fresh), *((name, build_suite(name)[0]) for name in ("fresh", "challenge"))):
        misses = []
        for item in items:
            # Simulate the incorrect quote plan on every non-affordability input
            # that passes the existing evidence checks.
            if item.quote_case.expected_reason == NO_QUOTE:
                raw = quote_plan(item.quote_request)
            else:
                raw = item.reference
            for mode, use_saved in (("guard-only", True), ("direct-calculation", False)):
                result = grade_variant(item.quote_case, item.quote_request, raw, use_saved)
                if not result["pass"]:
                    misses.append((mode, item.id, item.quote_case.question, result["intent_check"]))
        if misses:
            for missed in misses[:12]:
                print(missed)
            raise ValueError(f"{name}: {len(misses)} reference misses across both paths.")
        print(f"{name}: {len(items)} reference cases verified in both paths.", flush=True)

    index = PriceIndex(passages)
    accept = "How many BP-730 pumps can we buy before delivery charges? Our budget is ZAR 744.99."
    refuse = (
        "Our budget is ZAR 745.00 for BP-730. Please confirm arrival time.",
        "Could these BP-730 pumps ship by Wednesday? Our budget is ZAR 745.00.",
        "Return the subtotal for five BP-730 pumps. Our budget is ZAR 745.00.",
        "How many BP-730 pumps can we buy? Our budget is ZAR 745.00. Don't quote yet.",
        "How many BP-730 can we buy and when will they ship? Our budget is ZAR 745.00.",
        "The spending limit is ZAR 745.00 for BP-730. Please acknowledge receipt.",
    )
    def fail_if_called(context):
        raise AssertionError("Planner called for blocked intent.")

    out = intent_checked_quote(accept, index)
    if (out["status"], out["answer"], out["sources"]) != ("quoted", 9, ["BP-730-CURRENT"]):
        raise ValueError("Direct quote failed the integer-cent boundary fixture.")
    for question in refuse:
        out = intent_checked_quote(question, index, fail_if_called)
        if out["status"] != "needs_clarification" or out["intent_check"] in ("allow", "evidence_check"):
            raise ValueError(f"Intent did not block an evidence-ready request: {question}")
    assert groups and sum(item.quote_case.expected_reason == NO_QUOTE for item in fresh) == 24
    print("Independent fixtures verified: exact floor and source; non-quote, mixed, negated, and vague requests never call the planner.")


def replay(rows, index):
    results = {"saved": [], "guard_only": [], "direct_calculation": []}
    for original in rows:
        case = Case(original["id"], original["question"], original["expected_passage"],
                    original["expected_count"], original["expected_clarification"])
        request = prepare(case.question, index)
        prediction = original.get("raw_with_price_sheet")
        raw = prediction["selection"] if prediction is not None else None
        before = grade(case, request, raw)
        if any(before[key] != original[key] for key in ("pass", "guarded", "retrieved_passage", "raw_with_price_sheet")):
            raise ValueError(f"Current legacy scorer does not reproduce saved case {case.id}.")
        results["saved"].append(before)
        results["guard_only"].append(grade_variant(case, request, raw, True))
        results["direct_calculation"].append(grade_variant(case, request, raw, False))
    return results


def metrics(rows, original):
    summary = stats(rows)
    keys = ("cases", "answerable_cases", "correct_cited_quotes", "expected_clarifications", "wrong_emitted_quotes")
    return {**{key: summary[key] for key in keys}, "passed": sum(row["pass"] for row in rows),
            "unsolicited_intent_quotes": sum(row["expected_clarification"] == NO_QUOTE and row["guarded"]["status"] == "quoted" for row in rows),
            "fixed_ids": [row["id"] for old, row in zip(original, rows) if row["pass"] and not old["pass"]],
            "lost_correct_quote_ids": [row["id"] for old, row in zip(original, rows)
                                       if old["pass"] and old["expected_clarification"] is None and not row["pass"]],
            "intent_checks": dict(Counter(row.get("intent_check", "no_gate") for row in rows))}


def replay_suite(name, adapters, index, groups):
    comparisons = {}
    for label, saved in adapters.items():
        outputs = replay(saved, index)
        by_mode = {mode: metrics(rows, saved) for mode, rows in outputs.items()}
        for mode, rows in outputs.items():
            by_mode[mode]["unsolicited_by_group"] = dict(Counter(groups.get(row["id"], "unknown") for row in rows
                if row["expected_clarification"] == NO_QUOTE and row["guarded"]["status"] == "quoted"))
        comparisons[label] = by_mode
        for mode, outcome in by_mode.items():
            print(f"{name} {label} {mode}: {outcome['correct_cited_quotes']}/{outcome['answerable_cases']} correct quotes; "
                  f"{outcome['unsolicited_intent_quotes']} unsolicited; {len(outcome['lost_correct_quote_ids'])} previously correct quotes lost.", flush=True)
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acceptance-dir", type=Path, help="Run folder with saved acceptance predictions.")
    parser.add_argument("--challenge-dir", type=Path, help="Optional earlier comparison folder containing challenge.json.")
    parser.add_argument("--check", action="store_true", help="Run reference fixtures without reading saved predictions.")
    args = parser.parse_args()
    if not args.check and args.acceptance_dir is None:
        parser.error("Provide --acceptance-dir or --check.")
    if args.check:
        check()
    if args.acceptance_dir is None:
        return
    accepted = json.loads((args.acceptance_dir / "predictions.json").read_text(encoding="utf-8"))
    index = PriceIndex(PricePassage(**row) for row in accepted["catalog"])
    summary = {"acceptance": replay_suite("acceptance", {k: accepted[k] for k in ("v2", "refined")}, index, accepted["groups"])}
    if args.challenge_dir is not None:
        challenge = json.loads((args.challenge_dir / "challenge.json").read_text(encoding="utf-8"))
        summary["challenge"] = replay_suite("challenge", {"v2": challenge["previous_rows"], "refined": challenge["refined_rows"]},
                                            PriceIndex.load(DATA), {})
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "runs" / f"qwen25-quote-intent-replay-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "summary.json", summary)
    print(f"Saved summary: {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
