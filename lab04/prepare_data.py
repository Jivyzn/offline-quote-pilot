"""Create a separate, reproducible mixed-task dataset from synthetic scenarios."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from common import LEGACY, ROOT, audit_data, canonical, digest, load_rows


def arithmetic(kind, rng):
    if kind == "total_flow":
        n, rate = rng.randint(1, 80), rng.randint(1, 45)
        if (n, rate) == (23, 12):
            return None
        scenario = {"kind": kind, "n": n, "rate": rate}
        facts = f"There are {n} pumps, each supplying {rate} L/min. Assume their flows add linearly."
        question = "What is the combined flow rate?"
        answer, unit, why = n * rate, "L/min", f"{n} * {rate} = {n * rate} L/min."
    elif kind == "pump_count":
        need, rate = rng.randint(1, 499), rng.randint(1, 99)
        if (need, rate) == (150, 40):
            return None
        answer = (need + rate - 1) // rate
        scenario = {"kind": kind, "need": need, "rate": rate}
        facts = f"A system needs at least {need} L/min. One pump supplies {rate} L/min. Assume flows add linearly."
        question = "What is the minimum whole number of pumps required?"
        unit, why = "pumps", f"ceil({need}/{rate}) = {answer} pumps."
    elif kind == "flow_conversion":
        rate = rng.randint(1, 10000)
        scenario = {"kind": kind, "rate": rate}
        facts = f"A pump supplies {rate} L/min."
        question = "Convert that flow rate to L/hour."
        answer, unit, why = rate * 60, "L/hour", f"{rate} * 60 = {rate * 60} L/hour."
    elif kind == "cost":
        n, quarters = rng.randint(1, 80), rng.randint(4, 4000)
        price = quarters / 4
        scenario = {"kind": kind, "n": n, "price_quarters": quarters}
        facts = f"A fictional price list quotes ZAR {price:.2f} per item. The order contains {n} items. Ignore taxes and delivery."
        question = "What is the total cost in ZAR?"
        answer, unit, why = n * price, "ZAR", f"{n} * {price:.2f} = {n * price:.2f} ZAR."
    elif kind == "budget":
        budget, price = rng.randint(1, 10000), rng.randint(1, 500)
        scenario = {"kind": kind, "budget": budget, "price": price}
        facts = f"The budget is ZAR {budget}. Each pump costs ZAR {price}. Ignore taxes and delivery."
        question = "What is the maximum whole number of pumps that can be bought?"
        answer, unit, why = budget // price, "pumps", f"floor({budget}/{price}) = {budget // price} pumps."
    else:
        ordered = rng.randint(1, 10000)
        delivered = rng.randint(0, ordered)
        scenario = {"kind": kind, "ordered": ordered, "delivered": delivered}
        facts = f"An order contains {ordered} items. So far, {delivered} items have been delivered."
        question = "How many items remain to be delivered?"
        answer, unit, why = ordered - delivered, "items", f"{ordered} - {delivered} = {ordered - delivered} items."
    return scenario, facts, question, {"answer": answer, "unit": unit, "explanation": why}, []


def decision(outcome, rng):
    voltage = rng.choice([6, 9, 12, 18, 24, 36, 48, 110, 220])
    need = rng.randint(2, 99)
    products = []
    requested = (outcome in (0, 3), outcome in (1, 3))
    reasons = []
    for label, fits in zip(("A", "B"), requested):
        state = [voltage, need + rng.randint(0, 60), True]
        if not fits:
            failed = rng.randint(0, 2)
            if failed == 0:
                state[0] = voltage + 1
            elif failed == 1:
                state[1] = need - 1
            else:
                state[2] = False
        products.append(state)
        checks = [state[0] == voltage, state[1] >= need, state[2]]
        reasons.append(label + (" meets all requirements" if all(checks) else " fails " +
                       ", ".join(name for name, yes in zip(("voltage", "flow", "continuous duty"), checks) if not yes)))
    scenario = {"kind": "selection", "voltage": voltage, "need": need, "products": products}
    if voltage == 12 and need == 10 and products == [[12, 8, False], [24, 16, True]]:
        return None
    sources = []
    for index, (label, state) in enumerate(zip(("A", "B"), products), 1):
        duty = "supports continuous operation" if state[2] else "is intermittent only"
        sources.append(f"[D{index}] Fictional pump {label} requires {state[0]} V, supplies {state[1]} L/min, and {duty}.")
    facts = "\n".join(sources) + f"\nThe customer has only {voltage} V and needs continuous operation at no less than {need} L/min."
    question = "Which pumps meet every requirement? Use exactly A, B, both, or neither as the answer."
    answer = ("A", "B", "neither", "both")[outcome]
    why = "; ".join(reasons) + ". [D1] [D2]"
    return scenario, facts, question, {"answer": answer, "unit": "", "explanation": why}, ["[D1]", "[D2]"]


def unknown(kind, rng, known=False):
    if kind == "price":
        n = rng.randint(1, 10000)
        if n == 6:
            return None
        quarters = rng.randint(4, 4000) if known else None
        scenario = {"kind": "unknown_price", "n": n, "known": known, "price_quarters": quarters}
        if known:
            facts = f"[D1] The customer ordered {n} pumps. The fictional unit price is ZAR {quarters / 4:.2f}. Ignore taxes and delivery."
            why = f"{n} * {quarters / 4:.2f} = {n * quarters / 4:.2f} ZAR. [D1]"
            answer, unit = n * quarters / 4, "ZAR"
        else:
            facts = f"[D1] The customer ordered {n} pumps. The supplied documents contain no unit prices or total prices."
            why = "The unit price is missing, so the total cost cannot be calculated. [D1]"
            answer, unit = None, ""
        question = "What is the total order cost?"
    else:
        voltage, rate = rng.randint(1, 250), rng.randint(1, 250)
        continuous = rng.choice([False, True]) if known else None
        scenario = {"kind": "unknown_duty", "voltage": voltage, "rate": rate, "known": known, "continuous": continuous}
        duty = ("It supports continuous operation." if continuous else "It is intermittent only.") if known else "Its continuous-duty capability is not stated."
        facts = f"[D1] A fictional pump requires {voltage} V and supplies {rate} L/min. {duty}"
        question = f"The customer has {voltage} V and requires continuous operation at {rate} L/min. Can this pump satisfy every requirement? Use yes, no, or null if the facts are insufficient."
        if known:
            answer, unit = ("yes" if continuous else "no"), ""
            why = ("All three requirements are satisfied." if continuous else "Intermittent-only duty fails the continuous-operation requirement.") + " [D1]"
        else:
            why = "Continuous-duty capability is unspecified, so suitability cannot be determined. [D1]"
            answer, unit = None, ""
    return scenario, facts, question, {"answer": answer, "unit": unit, "explanation": why}, ["[D1]"]


def wrap(facts, question, split, index):
    if split == "train":
        patterns = ("{facts}\n{question}", "Business enquiry:\n{facts}\nQuestion: {question}", "Use these facts:\n{facts}\nTask: {question}")
        return patterns[index % len(patterns)].format(facts=facts, question=question)
    if split == "validation":
        return f"Decision brief:\n{facts}\nPlease resolve this request: {question}"
    return f"Case information:\n{facts}\nRequested result:\n{question}"


def build(legacy=LEGACY / "data", destination=ROOT / "data"):
    if destination.exists():
        raise ValueError("Data directory already exists. Use --check; generation never overwrites it.")
    original = {split: load_rows(legacy / f"{split}.jsonl") for split in ("train", "validation", "test")}
    # The originals are inspected for split separation only, not model test responses.
    old_scenarios = {canonical(row["scenario"]) for rows in original.values() for row in rows}
    seen = set()
    all_rows = {}
    kinds = ("total_flow", "pump_count", "flow_conversion", "cost", "budget", "shortfall")
    for split, seed in (("train", 1042), ("validation", 2042), ("test", 3042)):
        rng = random.Random(seed)
        rows = []
        if split == "train":
            for old in original["train"]:
                rows.append({"id": "", "group_id": "legacy-" + old["group_id"], "task": "extraction_replay",
                             "thinking": False, "enquiry": old["enquiry"], "expected": old["expected"],
                             "rationale": "", "scenario": old["scenario"]})
        pairs = 500 if split == "train" else 100
        accepted = 0
        while accepted < pairs:
            q, v, rate = rng.randint(1, 999), rng.choice([6, 9, 12, 24, 48, 110, 220, 230]), rng.randint(1, 99)
            base = {"kind": "flow_pair", "quantity": q, "voltage": v, "rate": rate}
            pair_group = {key: value for key, value in base.items() if key != "rate"}
            key = canonical(pair_group)
            scenarios = [{"product": "pump", "quantity": q, "voltage_v": v, "flow_lpm": flow, "quantity_options": None} for flow in (None, rate)]
            if key in seen or any(canonical(scenario) in old_scenarios for scenario in scenarios):
                continue
            seen.add(key)
            # Both counterfactuals stay in the same split and same scenario group.
            group = digest(pair_group)
            for present in (False, True):
                stem = f"Please quote {q} {v}-volt pumps."
                flow = f" Required flow rate: {rate} L/min." if present else ""
                if split == "validation":
                    stem = f"Pricing enquiry: {q} pumps operating at {v} V."
                elif split == "test":
                    stem = f"Order enquiry for {q} pumps; specified voltage {v} V."
                rows.append({"id": "", "group_id": group, "task": "flow_contrast", "thinking": False,
                             "enquiry": stem + flow,
                             "expected": {"product": "pump", "quantity": q, "voltage_v": v,
                                          "missing_details": [] if present else ["required flow rate"]},
                             "rationale": "", "scenario": {**base, "flow_present": present}})
            accepted += 1
        counts = {"arithmetic": 1500 if split == "train" else 100,
                  "constraints": 1000 if split == "train" else 60,
                  "unknown": 500 if split == "train" else 40}
        for task, count in counts.items():
            accepted = 0
            while accepted < count:
                if task == "arithmetic":
                    case = arithmetic(kinds[accepted % len(kinds)], rng)
                elif task == "constraints":
                    case = decision(accepted % 4, rng)
                else:
                    case = unknown("price" if accepted % 4 < 2 else "duty", rng, known=accepted % 2 == 1)
                if case is None:
                    continue
                scenario, facts, question, target, sources = case
                key = canonical(scenario)
                if key in seen:
                    continue
                seen.add(key)
                enquiry = wrap(facts, question, split, accepted)
                for thinking in (False, True):
                    rows.append({"id": "", "group_id": digest(scenario), "task": task,
                                 "thinking": thinking, "enquiry": enquiry, "expected": target,
                                 "rationale": target["explanation"], "scenario": scenario,
                                 "available_sources": sources, "required_sources": sources})
                accepted += 1
        rng.shuffle(rows)
        for index, row in enumerate(rows, 1):
            row["id"] = f"{split}-{index:06d}"
        all_rows[split] = rows
    destination.mkdir(parents=True)
    manifest = {"notice": "Synthetic teaching data, not real business coverage. Oracle passages are supplied; this does not evaluate vector retrieval.",
                "generation_version": 1, "files": {},
                "legacy_training_sha256": hashlib.sha256((legacy / "train.jsonl").read_bytes()).hexdigest(),
                "held_out_notice": "Legacy validation/test records are not copied into mixed training. Paired flow cases and direct/thinking copies stay in one split."}
    for split, rows in all_rows.items():
        path = destination / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        manifest["files"][split] = {"examples": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return audit_data(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit_data() if args.check else build(), indent=2))
    print("PASS: targets, hashes, scenario groups, and cross-split enquiry separation.")


if __name__ == "__main__":
    main()
