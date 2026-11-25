"""Benchmark the indexed calculator planner on standard and reworded enquiries."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from indexed_plan import ROOT, SYSTEM_PROMPT, execute_selection, mark_question, messages_for
from planner_data import build_cases
from evaluate_calculator import QwenPlanner, load_comparison


class IndexedQwenPlanner(QwenPlanner):
    def plan(self, marked_questions):
        prompts = [
            self.tokenizer.apply_chat_template(
                messages_for(marked), tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            for marked in marked_questions
        ]
        batch = self.tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            ids = self.model.generate(**batch, do_sample=False, max_new_tokens=128,
                                      pad_token_id=self.tokenizer.pad_token_id)
        return self.tokenizer.batch_decode(ids[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)


def score_plan(case, marked, raw, grade):
    result = execute_selection(raw, marked)
    if case.source is None:
        correct = result.status == "abstained"
    else:
        correct = result.answer is not None and grade(result.answer, case.source)["task_pass"]
    return {
        "id": case.id, "group_id": case.group_id, "suite": case.suite,
        "operation": case.target["op"] or "abstain", "enquiry": case.question,
        "tagged_enquiry": marked.text, "raw_selection": raw, "reference_selection": case.target,
        "selection_matches": result.selection == case.target, "status": result.status,
        "final_answer": result.answer, "expected": case.source["expected"] if case.source else None,
        "task_pass": correct, "error": result.error,
    }


def group_metrics(rows):
    total = len(rows)
    passed = sum(row["task_pass"] for row in rows)
    selected = sum(row["selection_matches"] for row in rows)
    return {
        "cases": total, "pass": passed, "pass_percent": round(100 * passed / total, 2) if total else None,
        "exact_selections": selected, "selection_percent": round(100 * selected / total, 2) if total else None,
        "outcomes": dict(Counter(row["status"] for row in rows)),
    }


def summarize(rows, comparison=None):
    metrics = {"all": group_metrics(rows), "by_suite": {}}
    for suite in sorted({row["suite"] for row in rows}):
        subset = [row for row in rows if row["suite"] == suite]
        data = group_metrics(subset)
        data["by_operation"] = {
            op: group_metrics([row for row in subset if row["operation"] == op])
            for op in sorted({row["operation"] for row in subset})
        }
        metrics["by_suite"][suite] = data
    if comparison is not None:
        counts = dict.fromkeys(("both_passed", "indexed_only", "previous_only", "neither_passed"), 0)
        for row in rows:
            if row["suite"] == "standard":
                before, now = comparison[row["group_id"]], row["task_pass"]
                counts[{(True, True): "both_passed", (False, True): "indexed_only",
                        (True, False): "previous_only", (False, False): "neither_passed"}[before, now]] += 1
        metrics["standard_paired_comparison"] = counts
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--suite", choices=("all", "standard", "challenge", "abstention"), default="all")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--compare", type=Path, help="Optional Lab 04 predictions on the same split, standard suite only.")
    parser.add_argument("--check", action="store_true", help="Run the reference selections on CPU without a model.")
    parser.add_argument("--question", help="Try one arithmetic enquiry with the selected adapter.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    if args.compare and (args.suite not in ("all", "standard") or args.check or args.question is not None):
        parser.error("--compare requires a model benchmark that includes the standard suite.")
    if args.question is not None and (args.check or not args.question.strip()):
        parser.error("Supply one nonempty question without --check.")
    if args.adapter and not args.adapter.is_dir():
        parser.error("Adapter directory not found: " + str(args.adapter))

    if args.question is not None:
        marked = mark_question(args.question)
        planner = IndexedQwenPlanner(args.model, args.adapter)
        raw = planner.plan([marked])[0]
        result = execute_selection(raw, marked)
        print(json.dumps({"tagged_enquiry": marked.text, "raw_selection": raw, "status": result.status,
                          "final_answer": result.answer, "error": result.error}, indent=2))
        return

    cases, source, dataset_hash, grade = build_cases(args.split)
    if args.suite != "all":
        cases = [case for case in cases if case.suite == args.suite]
    if args.check:
        records = [score_plan(case, mark_question(case.question), json.dumps(case.target), grade)
                   for case in cases]
        print("REFERENCE CHECK (using known correct selections; no model used)")
        print(json.dumps(summarize(records), indent=2))
        if not all(row["task_pass"] and row["selection_matches"] for row in records):
            raise SystemExit("Reference check failed.")
        return

    comparison = load_comparison(args.compare, [case.source for case in cases if case.suite == "standard"]) if args.compare else None
    if args.split == "test":
        print("Final test: run only after choosing the planner and prompts.", flush=True)
    print("Loading cached, unquantized 16-bit Qwen weights.", flush=True)
    planner = IndexedQwenPlanner(args.model, args.adapter)
    cuda = planner.torch.cuda
    directory = ROOT / "runs" / ("planner-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    directory.mkdir(parents=True, exist_ok=False)
    print(f"Evaluating {len(cases)} questions. Outputs: {directory}", flush=True)
    records = []
    status = "complete"
    cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        with (directory / "predictions.jsonl").open("w", encoding="utf-8") as handle:
            for i in range(0, len(cases), args.batch_size):
                batch = cases[i:i + args.batch_size]
                marked = [mark_question(case.question) for case in batch]
                # The model sees only the labelled question, never the reference selection.
                generated = planner.plan(marked)
                if len(generated) != len(batch):
                    raise RuntimeError("Expected one generated selection per question.")
                for case, text, raw in zip(batch, marked, generated):
                    row = score_plan(case, text, raw, grade)
                    records.append(row)
                    handle.write(json.dumps(row) + "\n")
                handle.flush()
                if len(records) == len(cases) or i == 0 or len(records) % (args.batch_size * 5) == 0:
                    print(f"{len(records)}/{len(cases)} | correct: {sum(r['task_pass'] for r in records)}", flush=True)
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception:
        status = "failed"
        raise
    finally:
        report = {
            "status": status, "model": args.model, "adapter": str(args.adapter) if args.adapter else None,
            "split": args.split, "suite": args.suite, "requested_cases": len(cases),
            "lab04_split_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "indexed_dataset_sha256": dataset_hash, "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
            "batch_size": args.batch_size, "do_sample": False, "max_new_tokens": 128,
            "comparison_predictions": str(args.compare) if args.compare else None,
            "wall_seconds": round(time.perf_counter() - start, 3),
            "peak_pytorch_tensor_memory_mib": round(cuda.max_memory_allocated() / 2**20, 1),
            **summarize(records, comparison),
        }
        (directory / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("\nFINAL METRICS\n" + json.dumps(report, indent=2))
        print("\nFIRST FIVE FAILURES\n" + json.dumps([r for r in records if not r["task_pass"]][:5], indent=2))


if __name__ == "__main__":
    main()
