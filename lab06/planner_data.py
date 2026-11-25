"""Build planner training and evaluation cases from disjoint Lab 04 splits."""

from dataclasses import dataclass
import hashlib
import json
import random
from string import Formatter

from indexed_plan import ROOT, execute_selection, mark_question
from evaluate_calculator import lab_rows, reference_plan

ABSTAIN = {"op": None, "a": None, "b": None}

TRAIN_REWRITES = {
    "total_flow": "Ticket {ref}. Each pump provides {b} L/min. We will run {a} pumps together and the flows add. Give the combined L/min.",
    "min_pumps": "Order ref {ref}. Each pump moves {b} L/min. I need at least {a} L/min. Give the fewest whole pumps, assuming the flows add.",
    "flow_per_hour": "Job {ref}: the pump moves {a} L/min. Convert to litres per hour.",
    "total_cost": "Quote ref {ref}: We want {a} units. The price per unit is ZAR {b}. What is the total before extras?",
    "max_affordable": "Budget ticket {ref}. One pump costs ZAR {b}. My budget before extras is ZAR {a}. How many whole pumps fit?",
    "remaining_items": "Dispatch {ref}. We received {b} items so far. The full order was {a} items. How many are still outstanding?",
}
CHALLENGE_REWRITES = {
    "total_flow": "Each of our pumps can deliver {b} litres per minute. The job reference is {ref}. If all {a} pumps operate and their outputs add, how much flows per minute in total?",
    "min_pumps": "On work order {ref}, a single pump can move {b} litres each minute. What whole number of those pumps will give at least {a} litres each minute when their flows are added?",
    "flow_per_hour": "The datasheet gives {a} litres per minute for unit reference {ref}. What is the rate if we express it in litres per hour?",
    "total_cost": "A purchase request lists {a} items under reference {ref}. Supplier rate: {b} ZAR for one item. How much for the lot before any extra charges?",
    "max_affordable": "At a unit price of ZAR {b}, how many pumps can we buy without going over ZAR {a}? Reference {ref}; ignore additional charges.",
    "remaining_items": "Warehouse note: {b} items arrived against order {ref}, which calls for {a} items. What is the undelivered quantity?",
}
TRAIN_MISSING = (
    "How much for {a} items before taxes? No unit price provided.",
    "We require {a} L/min. We don't have the per-pump capacity. How many pumps should we order?",
    "I have ZAR {a} for pumps. The seller hasn't quoted a price per pump. How many can I afford?",
    "Each pump provides {a} L/min. The number of pumps running is unknown. What is their combined rate?",
    "{a} items arrived. We do not know the original order quantity. How many are still outstanding?",
    "What is the price after a {a}% discount on an item that costs ZAR {b}?",
)
CHALLENGE_MISSING = (
    "The purchase needs {a} units. The supplier did not include pricing. Calculate the total.",
    "The job specification says a minimum total of {a} litres a minute. No rating for one pump is given. What minimum count should we buy?",
    "Our spending ceiling is ZAR {a}; we are still waiting for quotes. How many whole pumps fit within it?",
    "Can you calculate our total pumping rate? Each one is rated {a} L/min, but we do not have a unit count.",
    "Delivery slip shows {a} items. The original purchase order is unavailable; how many are left to ship?",
    "The list price is ZAR {b}. How much money will I save with a {a}% discount?",
)


@dataclass(frozen=True)
class Case:
    id: str
    group_id: str
    suite: str
    question: str
    target: dict
    source: dict | None = None


def _target(op, a, b):
    return {"op": op, "a": f"N{a}", "b": None if b is None else f"N{b}"}


def _as_valid_case(case, gold):
    result = execute_selection(json.dumps(case.target), mark_question(case.question))
    if result.status != "computed" or result.plan != gold:
        raise ValueError(f"Incorrect reference labels in {case.id}: {result.error or result.plan}")
    return case


def cases_for_row(row, split, index):
    gold = reference_plan(row)
    normal_order = (2, 1) if gold.op == "total_cost" else (1, None if gold.b is None else 2)
    standard = _as_valid_case(Case(
        row["id"], row["group_id"], "standard", row["enquiry"], _target(gold.op, *normal_order), row,
    ), gold)
    template = (TRAIN_REWRITES if split == "train" else CHALLENGE_REWRITES)[gold.op]
    # Label order is known only when generating the teaching/reference examples.
    order = [field for _, field, _, _ in Formatter().parse(template) if field is not None]
    if len(order) != len(set(order)):
        raise ValueError("The reference template has repeated number roles.")
    question = template.format(a=format(gold.a, ",f"), b=None if gold.b is None else format(gold.b, ",f"),
                               ref=8_000_000 + index)
    rewritten = _as_valid_case(Case(
        row["id"] + "-rewrite", row["group_id"], "challenge", question,
        _target(gold.op, order.index("a") + 1, None if gold.b is None else order.index("b") + 1), row,
    ), gold)
    return standard, rewritten


def abstention_cases(split):
    limit = 600 if split == "train" else 24
    patterns = TRAIN_MISSING if split == "train" else CHALLENGE_MISSING
    rng = random.Random({"train": 610, "validation": 620, "test": 630}[split])
    for i in range(limit):
        a = (i // len(patterns)) + {"train": 1, "validation": 501, "test": 601}[split]
        b = rng.randrange(140, 990)
        question = patterns[i % len(patterns)].format(a=a, b=b)
        key = f"{split}-abstain-{i + 1:04d}"
        yield Case(key, key, "abstention", question, dict(ABSTAIN))


def build_cases(split):
    rows, data_file, grade = lab_rows(split)
    if split == "train" and any(not row["id"].startswith("train-") for row in rows):
        raise ValueError("Training may only use Lab 04 train records.")
    cases = [case for i, row in enumerate(rows, 1) for case in cases_for_row(row, split, i)]
    cases.extend(abstention_cases(split))
    if len(cases) != len({case.id for case in cases}) or len(cases) != len({case.question for case in cases}):
        raise ValueError(f"Duplicate ID or question in {split}.")
    digest = hashlib.sha256()
    for case in cases:
        digest.update(json.dumps([case.id, case.question, case.target], sort_keys=True).encode())
        digest.update(b"\n")
    return cases, data_file, digest.hexdigest(), grade
