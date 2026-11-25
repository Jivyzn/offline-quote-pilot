"""Replace the Lab 06 training rewrites with position-balanced examples."""

from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
from itertools import permutations
import json
from pathlib import Path
import random
import sys

LAB06 = Path(__file__).resolve().parents[1] / "lab06"
sys.path.insert(0, str(LAB06))
from planner_data import build_cases as original_build_cases, reference_plan
from indexed_plan import execute_selection, mark_question


# Each fact contains one number. The query contains none, so the order of
# the fact clauses determines which labels the model should select.
FACTS = {
    "total_flow": {
        "a": ("We are running {n} pumps together.", "The setup has {n} pumps in operation."),
        "b": ("Each pump moves {n} L/min.", "A single pump delivers {n} litres per minute."),
        "query": ("If their flows add, what is their combined flow per minute?",
                  "Give the total in L/min, assuming the flows add."),
    },
    "min_pumps": {
        "a": ("The job needs at least {n} L/min.", "Our minimum required flow is {n} litres per minute."),
        "b": ("One pump can supply {n} L/min.", "Each pump is rated for {n} litres per minute."),
        "query": ("With additive flow, what is the fewest whole pumps that meet the requirement?",
                  "How many whole pumps do we need at minimum if their flows add?"),
    },
    "flow_per_hour": {
        "a": ("The pump moves {n} L/min.", "The measured flow is {n} litres per minute."),
        "query": ("Convert that flow to litres per hour.", "What is the same rate in L/h?"),
    },
    "total_cost": {
        "a": ("The customer needs {n} items.", "We want to purchase {n} units."),
        "b": ("The unit price is ZAR {n}.", "The supplier charges ZAR {n} per item."),
        "query": ("What will the entire order cost before extras?", "Calculate the total price before extra charges."),
    },
    "max_affordable": {
        "a": ("Our total budget is ZAR {n}.", "We can spend at most ZAR {n}."),
        "b": ("One pump costs ZAR {n}.", "The supplier charges ZAR {n} for each pump."),
        "query": ("Ignoring extras, what is the maximum number of whole pumps we can afford?",
                  "How many whole pumps fit within the budget before any extra charges?"),
    },
    "remaining_items": {
        "a": ("We ordered {n} items in total.", "The purchase order calls for {n} items overall."),
        "b": ("So far we have received {n} items.", "The warehouse has already taken delivery of {n} items."),
        "query": ("How many items from the order have yet to arrive?", "What is the remaining undelivered count?"),
    },
}
REFERENCES = ("Order reference: {n}.", "The ticket number is {n}.", "Use job reference {n}.")


def build_cases(split):
    if split != "train":
        raise ValueError("Use the unchanged Lab 06 evaluator for validation and test.")
    original, source, _, grade = original_build_cases(split)
    rng = random.Random(707)
    layouts = {}
    for op, facts in FACTS.items():
        layouts[op] = list(permutations(("a", "b", "ref") if "b" in facts else ("a", "ref")))
        rng.shuffle(layouts[op])
    seen = Counter()
    cases = []
    for case in original:
        if case.suite != "challenge":
            cases.append(case)
            continue
        gold = reference_plan(case.source)
        facts = FACTS[gold.op]
        cycle, position = divmod(seen[gold.op], len(layouts[gold.op]))
        order = layouts[gold.op][position]
        seen[gold.op] += 1
        # Each layout gets references both near the operand magnitudes and far
        # above them. The offset for this row keeps the references unique.
        ref = (100 if cycle % 2 == 0 else 8_000_000) + len(cases)
        values = {"a": format(gold.a, ",f"), "ref": f"{ref:,}"}
        if gold.b is not None:
            values["b"] = format(gold.b, ",f")
        clauses = [rng.choice(REFERENCES if role == "ref" else facts[role]).format(n=values[role])
                   for role in order]
        text = " ".join((*clauses, rng.choice(facts["query"])))
        target = {"op": gold.op, "a": f"N{order.index('a') + 1}",
                  "b": f"N{order.index('b') + 1}" if "b" in order else None}
        marked = mark_question(text)
        outcome = execute_selection(json.dumps(target), marked)
        if len(marked.values) != len(order) or outcome.status != "computed" or outcome.plan != gold:
            raise ValueError(f"Wrong role labels for {case.id}: {outcome.error or outcome.plan}")
        cases.append(replace(case, question=text, target=target))
    if len({case.question for case in cases}) != len(cases):
        raise ValueError("The balanced training set has duplicate questions.")
    digest = hashlib.sha256()
    for case in cases:
        digest.update(json.dumps([case.id, case.question, case.target], sort_keys=True).encode())
        digest.update(b"\n")
    return cases, source, digest.hexdigest(), grade


def layout_counts(cases):
    counts = defaultdict(Counter)
    for case in cases:
        if case.suite == "challenge":
            target = case.target
            order = ["ref"] * (3 if target["b"] else 2)
            for role in ("a", "b"):
                if target[role] is not None:
                    order[int(target[role][1:]) - 1] = role
            counts[target["op"]]["/".join(order)] += 1
    return counts


if __name__ == "__main__":
    cases, _, digest, _ = build_cases("train")
    print(json.dumps({"training_cases": len(cases),
                      "by_suite": Counter(case.suite for case in cases),
                      "layout_counts": layout_counts(cases), "dataset_sha256": digest}, indent=2))
