"""Measure Qwen's calculator plans and exact results on Lab 04 arithmetic."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys
import time

from calculator import PLAN_PROMPT, Plan, run_plan

ROOT = Path(__file__).resolve().parent
LAB04 = ROOT.parent / "lab04"


def reference_plan(row):
    """Evaluation only. Never supply a scenario or a gold answer to the model."""
    scenario = row["scenario"]
    kind = scenario["kind"]
    if kind == "cost":
        return Plan("total_cost", Decimal(scenario["n"]), Decimal(scenario["price_quarters"]) / 4)
    op, names = {
        "total_flow": ("total_flow", ("n", "rate")),
        "pump_count": ("min_pumps", ("need", "rate")),
        "flow_conversion": ("flow_per_hour", ("rate", None)),
        "budget": ("max_affordable", ("budget", "price")),
        "shortfall": ("remaining_items", ("ordered", "delivered")),
    }[kind]
    return Plan(op, *(None if name is None else Decimal(scenario[name]) for name in names))


def lab_rows(split):
    if not (LAB04 / "data" / f"{split}.jsonl").is_file():
        raise SystemExit("Keep lab05 next to your existing lab04 and lab02 directories.")
    sys.path.insert(0, str(LAB04))
    from common import audit_data, load_rows, score_final
    audit_data(LAB04 / "data")
    split_path = LAB04 / "data" / f"{split}.jsonl"
    rows = [r for r in load_rows(split_path) if r["task"] == "arithmetic" and not r["thinking"]]
    if not rows or len({r["group_id"] for r in rows}) != len(rows):
        raise ValueError("Expected one direct arithmetic record per scenario group.")
    return rows, split_path, score_final


def load_comparison(path, rows):
    selected = {row["group_id"]: row for row in rows}
    scores = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            previous = json.loads(line)
            key = previous["group_id"]
            if previous["task"] != "arithmetic" or key not in selected:
                continue
            current = selected[key]
            if key in scores or any(previous[k] != current[k] for k in ("enquiry", "expected")):
                raise ValueError("Comparison must contain one prediction per identical arithmetic case.")
            passed = previous["scores"]["task_pass"]
            if type(passed) is not bool:
                raise ValueError("Invalid task_pass value in comparison predictions.")
            scores[key] = passed
    if set(scores) != set(selected):
        raise ValueError("Comparison predictions are missing some of the selected cases.")
    return scores


def evaluate_output(raw_plan, row, score_final):
    # Only the question and the model's plan enter the runtime calculation.
    plan, status, answer, error = run_plan(raw_plan, row["enquiry"])
    gold = reference_plan(row)
    score = score_final(answer, row) if answer is not None else None
    return {
        "id": row["id"], "group_id": row["group_id"], "enquiry": row["enquiry"],
        "operation": gold.op, "reference_plan": json.loads(gold.to_json()),
        "expected": row["expected"], "raw_plan": raw_plan,
        "selected_plan": json.loads(plan.to_json()) if plan else None,
        "plan_matches": plan == gold, "status": status,
        "final_answer": answer, "task_pass": bool(score and score["task_pass"]), "error": error,
    }


def summarize(records, comparison=None):
    result = {}
    for op in ("all", *sorted({row["operation"] for row in records})):
        subset = [row for row in records if op == "all" or row["operation"] == op]
        total = len(subset)
        outcomes = Counter(row["status"] for row in subset)
        matches = sum(row["plan_matches"] for row in subset)
        passed = sum(row["task_pass"] for row in subset)
        result[op] = {
            "cases": total, "plan_matches": matches, "plan_accuracy_percent": round(100 * matches / total, 2) if total else None,
            "task_pass": passed, "pass_percent": round(100 * passed / total, 2) if total else None,
            "outcomes": dict(outcomes),
        }
        if comparison is not None:
            counts = dict.fromkeys(("both_passed", "calculator_only", "previous_only", "neither_passed"), 0)
            for row in subset:
                before, after = comparison[row["group_id"]], row["task_pass"]
                label = {(True, True): "both_passed", (False, True): "calculator_only",
                         (True, False): "previous_only", (False, False): "neither_passed"}[before, after]
                counts[label] += 1
            result[op]["paired_comparison"] = counts
    return result


class QwenPlanner:
    def __init__(self, model_name, adapter):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available():
            raise SystemExit("Use the CUDA-enabled WSL virtual environment from Lab 04.")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float16, device_map={"": 0}, local_files_only=True,
        )
        if adapter is not None:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter), is_trainable=False)
        self.model.eval()

    def plan(self, questions):
        prompts = [
            self.tokenizer.apply_chat_template(
                [{"role": "system", "content": PLAN_PROMPT}, {"role": "user", "content": question}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            for question in questions
        ]
        inputs = self.tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=128,
                                      pad_token_id=self.tokenizer.pad_token_id)
        return self.tokenizer.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--compare", type=Path, help="Optional Lab 04 predictions.jsonl on the same split.")
    parser.add_argument("--question", help="Run the planner and calculator on one custom arithmetic question.")
    parser.add_argument("--check-calculator", action="store_true", help="CPU check with known correct inputs; not a model score.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    if args.question is not None and (not args.question.strip() or args.compare or args.check_calculator):
        parser.error("Provide a nonempty question alone, without --compare or --check-calculator.")
    if args.check_calculator and args.compare:
        parser.error("A known-input test cannot be compared with model predictions.")
    if args.adapter and not args.adapter.is_dir():
        parser.error("Adapter directory not found: " + str(args.adapter))

    if args.question is not None:
        planner = QwenPlanner(args.model, args.adapter)
        raw = planner.plan([args.question])[0]
        _, status, answer, error = run_plan(raw, args.question)
        print(json.dumps({"raw_plan": raw, "status": status, "final_answer": answer, "error": error}, indent=2))
        return

    rows, data_file, score_final = lab_rows(args.split)
    if args.check_calculator:
        evaluated = [evaluate_output(reference_plan(row).to_json(), row, score_final) for row in rows]
        print("CALCULATOR CHECK WITH KNOWN INPUTS (no model was used)")
        print(json.dumps(summarize(evaluated), indent=2))
        if not all(row["task_pass"] for row in evaluated):
            raise SystemExit("Some known-input calculator checks failed.")
        return

    comparison = load_comparison(args.compare, rows) if args.compare else None
    if args.split == "test":
        print("Final test split: use only after the planner and calculator choices are fixed.", flush=True)
    print("Loading cached, unquantized 16-bit Qwen weights.", flush=True)
    planner = QwenPlanner(args.model, args.adapter)
    torch = planner.torch
    directory = ROOT / "runs" / ("calculator-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    directory.mkdir(parents=True, exist_ok=False)
    print(f"Evaluating {len(rows)} arithmetic cases. Outputs: {directory}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    records = []
    status = "complete"
    try:
        with (directory / "predictions.jsonl").open("w", encoding="utf-8") as handle:
            for i in range(0, len(rows), args.batch_size):
                batch = rows[i:i + args.batch_size]
                plans = planner.plan([row["enquiry"] for row in batch])
                for raw, row in zip(plans, batch):
                    record = evaluate_output(raw, row, score_final)
                    records.append(record)
                    handle.write(json.dumps(record) + "\n")
                handle.flush()
                print(f"{len(records)}/{len(rows)} | correct: {sum(r['task_pass'] for r in records)}", flush=True)
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception:
        status = "failed"
        raise
    finally:
        report = {
            "status": status, "model": args.model, "adapter": str(args.adapter) if args.adapter else None,
            "split": args.split, "dataset_sha256": hashlib.sha256(data_file.read_bytes()).hexdigest(),
            "planner_prompt_sha256": hashlib.sha256(PLAN_PROMPT.encode()).hexdigest(),
            "batch_size": args.batch_size, "do_sample": False, "max_new_tokens": 128,
            "comparison_predictions": str(args.compare) if args.compare else None,
            "scoring_notice": "Final calculator JSON uses the original Lab 04 scorer. Gold plans are used only for scoring; no predictions are repaired. A literal match does not verify operand roles.",
            "wall_seconds": round(time.perf_counter() - start, 3),
            "peak_pytorch_tensor_memory_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "by_operation": summarize(records, comparison),
        }
        (directory / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("\nFINAL METRICS\n" + json.dumps(report, indent=2))
        print("\nFIRST FIVE FAILURES\n" + json.dumps([row for row in records if not row["task_pass"]][:5], indent=2))


if __name__ == "__main__":
    main()
