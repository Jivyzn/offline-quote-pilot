"""Generate or audit synthetic enquiries for the first LoRA experiment."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from task import SYSTEM_PROMPT, messages_for, schema_errors

ROOT = Path(__file__).resolve().parent
TEMPLATES = {
    "train": [
        "Please quote me for {order}. {flow}",
        "Hi, could you supply {order}? {flow}",
        "I need {order}. Please send a quotation. {flow}",
        "Purchase enquiry: {order}. {flow}",
        "We would like to order {order}. {flow}",
    ],
    "validation": [
        "For our workshop, can I get a price for {order}? {flow}",
        "Quote request below:\n{order}.\n{flow}",
    ],
    "test": [
        "Our next order requires {order}. What would you need to quote? {flow}",
        "Kindly prepare a quotation covering {order}. {flow}",
        "The maintenance team is sourcing {order}. Please assist. {flow}",
    ],
}
ALIASES = {
    "pump": ["pump", "water pump", "transfer pump"],
    "motor": ["motor", "electric motor", "replacement motor"],
    "fan": ["fan", "cooling fan", "extraction fan"],
    "valve": ["valve", "solenoid valve", "control valve"],
}


def number_word(number):
    small = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
             "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
             "sixteen", "seventeen", "eighteen", "nineteen"]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    if number < 20:
        return small[number]
    if number < 100:
        return tens[number // 10] + ("-" + small[number % 10] if number % 10 else "")
    return str(number)


def expected_for(scenario):
    expected = {field: scenario[field] for field in ("product", "quantity", "voltage_v")}
    missing = [field for field, value in expected.items() if value is None]
    if scenario["product"] == "pump" and scenario["flow_lpm"] is None:
        missing.append("required flow rate")
    return {**expected, "missing_details": missing}


def group_id(scenario):
    canonical = json.dumps(scenario, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def sample_scenario(rng):
    product = rng.choice(["pump", "pump", "motor", "fan", "valve"])
    if rng.random() < 0.10:
        product = None
    quantity = None if rng.random() < 0.15 else rng.randint(1, 250)
    quantity_options = sorted(rng.sample(range(1, 251), 2)) if quantity is None and rng.random() < 0.8 else None
    voltage = None if rng.random() < 0.20 else rng.choice([5, 6, 9, 12, 18, 24, 36, 48, 110, 120, 220, 230, 240])
    flow = None
    if product == "pump" and rng.random() < 0.50:
        flow = rng.choice([0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80])
    return {"product": product, "quantity": quantity, "voltage_v": voltage, "flow_lpm": flow, "quantity_options": quantity_options}


def render_enquiry(scenario, split, rng):
    product, quantity, voltage, flow = (scenario[key] for key in ("product", "quantity", "voltage_v", "flow_lpm"))
    noun = rng.choice(ALIASES[product]) if product else rng.choice(["item", "unit"])
    if quantity != 1:
        noun += "s"
    quantity_text = rng.choice(["some", "an unspecified number of"]) if quantity is None else (
        number_word(quantity) if rng.random() < 0.35 else str(quantity)
    )
    voltage_text = "" if voltage is None else f"{voltage}-volt "
    order = f"{quantity_text} {voltage_text}{noun}"
    flow_text = "" if flow is None else f"Required flow rate: {flow:g} L/min."
    template_index = rng.randrange(len(TEMPLATES[split]))
    enquiry = TEMPLATES[split][template_index].format(order=order, flow=flow_text).strip()
    if scenario["quantity_options"]:
        a, b = scenario["quantity_options"]
        enquiry += f" Quantity is not confirmed: either {a} or {b} units; please ask me to confirm."
    if voltage is None and rng.random() < 0.4:
        enquiry += " Voltage is still undecided."
    if rng.random() < 0.25:
        enquiry = f"Order reference PO-{rng.randint(10000, 99999)}. " + enquiry
    return enquiry, f"{split}-{template_index}"


def write_dataset(directory, counts, seed):
    directory.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    seen_groups = set()
    manifest = {
        "format_version": 1,
        "data_notice": "Synthetic rule-labelled teaching data, not real business records.",
        "seed": seed,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "files": {},
    }
    for split, count in counts.items():
        filename = directory / f"{split}.jsonl"
        accepted, attempts = 0, 0
        with filename.open("w", encoding="utf-8") as stream:
            while accepted < count:
                attempts += 1
                if attempts > max(10000, count * 300):
                    raise RuntimeError("Too many duplicate scenarios; expand the generator's value ranges.")
                scenario = sample_scenario(rng)
                identifier = group_id(scenario)
                if identifier in seen_groups:
                    continue
                seen_groups.add(identifier)
                enquiry, family = render_enquiry(scenario, split, rng)
                expected = expected_for(scenario)
                row = {
                    "id": f"{split}-{accepted + 1:06d}",
                    "group_id": identifier,
                    "template_family": family,
                    "enquiry": enquiry,
                    "expected": expected,
                    "scenario": scenario,
                    "messages": messages_for(enquiry, expected),
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                accepted += 1
        manifest["files"][split] = {
            "filename": filename.name,
            "count": count,
            "sha256": hashlib.sha256(filename.read_bytes()).hexdigest(),
        }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def audit_dataset(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    prompt_hash = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()
    if manifest["system_prompt_sha256"] != prompt_hash:
        raise ValueError("Task prompt changed: rebuild/version the data before evaluation.")
    seen_groups, seen_enquiries = set(), set()
    summary = {}
    for split, info in manifest["files"].items():
        filename = directory / info["filename"]
        if hashlib.sha256(filename.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError("File hash mismatch: " + str(filename))
        count, products, missing = 0, Counter(), Counter()
        with filename.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                row = json.loads(line)
                if row["group_id"] in seen_groups:
                    raise ValueError("A scenario repeats within or across splits.")
                seen_groups.add(row["group_id"])
                enquiry_key = " ".join(row["enquiry"].lower().split())
                if enquiry_key in seen_enquiries:
                    raise ValueError("An enquiry repeats within or across splits.")
                seen_enquiries.add(enquiry_key)
                if row["group_id"] != group_id(row["scenario"]):
                    raise ValueError("Scenario identity mismatch.")
                if row["expected"] != expected_for(row["scenario"]):
                    raise ValueError("Label/scenario mismatch.")
                errors = schema_errors(row["expected"])
                if errors:
                    raise ValueError(f"Invalid label in {split}:{line_number}: {errors}")
                if row["messages"] != messages_for(row["enquiry"], row["expected"]):
                    raise ValueError("Chat messages do not match the task/input/target.")
                if not row["template_family"].startswith(split + "-"):
                    raise ValueError("Incorrect template split.")
                products[str(row["expected"]["product"])] += 1
                missing.update(row["expected"]["missing_details"])
                count += 1
        if count != info["count"]:
            raise ValueError("Row count mismatch: " + split)
        summary[split] = {"examples": count, "products": dict(products), "missing_fields": dict(missing)}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--check", action="store_true", help="Audit the supplied data without rewriting it.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate this teaching dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-count", type=int, default=5000)
    parser.add_argument("--validation-count", type=int, default=500)
    parser.add_argument("--test-count", type=int, default=1000)
    args = parser.parse_args()
    counts = {"train": args.train_count, "validation": args.validation_count, "test": args.test_count}
    if any(count <= 0 for count in counts.values()):
        parser.error("Every split must contain at least one example.")
    if not args.check:
        if (args.data_dir / "manifest.json").exists() and not args.overwrite:
            parser.error("Data already exists. Use --check to audit it or --overwrite to regenerate it.")
        write_dataset(args.data_dir, counts, args.seed)
    summary = audit_dataset(args.data_dir)
    print(json.dumps(summary, indent=2))
    print("\nPASS: hashes, labels, schema, message format and scenario/enquiry separation.")
    print("These are synthetic exercises; real-world evaluation is still required.")


if __name__ == "__main__":
    main()
