"""Run the local, CPU-only pump affordability pilot."""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
LAB08 = ROOT / "lab08"
sys.path.insert(0, str(LAB08))
from quote_intent import intent_checked_quote, verified_affordability_plan
from quote_rag import PriceIndex, SKU, apply_plan, prepare


DEMO_CATALOG = LAB08 / "price_passages.jsonl"
MONEY = re.compile(r"(?:[0-9]{1,10}|[1-9][0-9]{0,2}(?:,[0-9]{3}){1,3})(?:\.[0-9]{1,2})?")
LIMIT = Decimal("1000000000")


def quote(sku, budget, catalog):
    code = sku.strip().upper()
    if not SKU.fullmatch(code):
        raise ValueError("Provide exactly one pump code, such as BP-106.")
    money = budget.strip()
    if not MONEY.fullmatch(money):
        raise ValueError("Use a nonnegative ZAR amount with at most two decimal places, such as 3071.00.")
    value = Decimal(money.replace(",", ""))
    if value > LIMIT:
        raise ValueError("Budget exceeds the supported maximum of ZAR 1,000,000,000.00.")
    amount = format(value, ".2f")
    # The explicit command establishes intent. Construct the evidence request
    # from typed fields so arbitrary customer text cannot authorize this path.
    request = prepare(f"How many {code} pumps can I buy? My budget is ZAR {amount}.", catalog)
    result = apply_plan(request, verified_affordability_plan(request))
    result = {"sku": code, "budget_zar": amount, **result}
    if result["status"] == "quoted":
        result["unit_price_zar"] = format(request.context.values[request.price_label], ".2f")
        result["scope"] = "before additional charges"
    elif result["reason"] == "planner_did_not_verify_budget_and_price":
        result["reason"] = "invalid_affordability_values"
    return result


def review(message, catalog):
    if not message.strip():
        raise ValueError("Provide a customer message to review.")
    result = intent_checked_quote(message, catalog)
    if result["status"] == "quoted":
        return {**result, "status": "draft", "scope": "before additional charges"}
    if result["intent_check"] == "allow":
        return {**result, "reason": "invalid_affordability_values"}
    if result["intent_check"] != "evidence_check":
        return {**result, "reason": result["intent_check"]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEMO_CATALOG,
                        help="Trusted price passage JSONL; defaults to the included fictional catalog.")
    subparsers = parser.add_subparsers(dest="action", required=True)
    quote_parser = subparsers.add_parser("quote", help="Calculate the maximum affordable whole quantity.")
    quote_parser.add_argument("--sku", required=True)
    quote_parser.add_argument("--budget-zar", required=True)
    review_parser = subparsers.add_parser("review", help="Review free text and return at most a draft.")
    review_parser.add_argument("--message", required=True)
    args = parser.parse_args()
    try:
        catalog = PriceIndex.load(args.catalog)
        result = quote(args.sku, args.budget_zar, catalog) if args.action == "quote" else review(args.message, catalog)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
