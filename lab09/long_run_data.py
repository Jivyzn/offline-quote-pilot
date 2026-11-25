"""Replay Lab 07 arithmetic while teaching budget, reference and price roles."""

from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
from string import Formatter
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab07"))
from balanced_data import build_cases as replay_data
from indexed_plan import execute_selection, mark_question
from planner_data import Case

# New teaching examples are synthetic. They do not read the Lab 08 catalog,
# any validation predictions, or the Lab 06 validation/test questions.
MONEY = (
    "The purchasing limit is ZAR {a}. Ticket {ref}. A pump is ZAR {b} each. What is the largest whole quantity before fees?",
    "Request {ref}: each unit costs ZAR {b}. The most we can pay is ZAR {a}. How many whole pumps are within the limit?",
    "For ZAR {b} per pump, what whole quantity can we get on a spending cap of ZAR {a}? Mark it as request {ref}.",
    "For ticket {ref} the spending cap is ZAR {a}. How many whole pumps before fees if unit cost is ZAR {b}?",
    "The spending limit is ZAR {a}. At ZAR {b} for each pump, how many fit? Note request {ref} separately.",
    "At ZAR {b} each, use ticket {ref} for the paperwork. We can pay up to ZAR {a}. Give the maximum whole count.",
)
WITH_PRICE = (
    "Ticket {ref}. We can commit up to ZAR {a} before fees. How many of the specified pumps fit?\n\nSupplier sheet: the current price is ZAR {b} per pump.",
    "What is the most whole pumps we can afford within ZAR {a}? Keep request {ref} separate.\n\nQuote from supplier: ZAR {b} per pump, excluding add-ons.",
    "Current price sheet: ZAR {b} per pump.\n\nEnquiry {ref}: our spending ceiling is ZAR {a}. Give the most whole pumps before extras.",
)
WITHOUT_PRICE = (
    "Ticket {ref}. I can spend up to ZAR {a}. How many pumps at the supplier's rate? The supplier hasn't published a unit price.",
    "Our purchasing cap is ZAR {a}. How many pumps can we order? Request {ref}.\n\nCurrent sheet: unit price unavailable.",
    "Request {ref}: I need the maximum whole number of pumps with a budget of ZAR {a}. No price sheet is included.",
)


def make_cases(cases):
    rng = random.Random(919)
    for i in range(4200):
        variants = MONEY if i < 2400 else WITH_PRICE if i < 3600 else WITHOUT_PRICE
        pattern = variants[i % len(variants)]
        price_cents = rng.randrange(3_000, 120_000)
        count = rng.randrange(1, 71)
        budget_cents = (price_cents * count, price_cents * count - 1,
                        rng.randrange(price_cents), price_cents * count + rng.randrange(price_cents))[i % 4]
        ref = (250 if rng.getrandbits(1) else 9_100_000) + i
        a, b = Decimal(budget_cents) / 100, Decimal(price_cents) / 100
        question = pattern.format(a=f"{a:,.2f}", b=f"{b:,.2f}", ref=ref)
        if i >= 3600:
            target = {"op": None, "a": None, "b": None}
        else:
            order = [key for _, key, _, _ in Formatter().parse(pattern) if key is not None]
            target = {"op": "max_affordable", "a": f"N{order.index('a') + 1}", "b": f"N{order.index('b') + 1}"}
        result = execute_selection(json.dumps(target), mark_question(question))
        if i >= 3600:
            assert result.status == "abstained", question
        else:
            assert result.status == "computed" and (result.plan.a, result.plan.b) == (a, b), question
        key = f"train-long-{i + 1:05d}"
        cases.append(Case(key, key, "budget_transfer", question, target))


def build_cases(split):
    cases, source, _, grade = replay_data(split)
    make_cases(cases)
    assert len(cases) == len({case.question for case in cases}) == 7800
    dataset = hashlib.sha256()
    for case in cases:
        dataset.update(json.dumps((case.id, case.question, case.target), sort_keys=True).encode() + b"\n")
    return cases, source, dataset.hexdigest(), grade


if __name__ == "__main__":
    cases, _, digest, _ = build_cases("train")
    print(json.dumps({"examples": len(cases), "by_operation": Counter(c.target["op"] or "abstain" for c in cases),
                      "dataset_sha256": digest}, indent=2))
