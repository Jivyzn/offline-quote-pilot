"""Replay the fixed 60-case quote benchmark with a Qwen planner."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lab08"))
from evaluate_quotes import DATA, Case, IndexedQwenPlanner, grade, stats
from quote_rag import PriceIndex, prepare


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", default="Qwen/Qwen3-0.6B")
    cli.add_argument("--adapter", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    cases = [Case(**row) for row in json.loads(
        (ROOT / "benchmarks/fresh-quotes-v1/cases.json").read_text(encoding="utf-8"))]
    index = PriceIndex.load(DATA)
    planner = IndexedQwenPlanner(args.model, args.adapter)
    rows = []
    for start in range(0, len(cases), 8):
        batch = [(case, prepare(case.question, index)) for case in cases[start:start + 8]]
        contexts = [req.context for _, req in batch if req.context is not None]
        plans = iter(planner.plan(contexts) if contexts else [])
        for case, req in batch:
            rows.append(grade(case, req, next(plans) if req.context is not None else None))
    summary = {**stats(rows), "passed": sum(r["pass"] for r in rows),
               "failed_ids": [r["id"] for r in rows if not r["pass"]]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump({"model": args.model, "adapter": str(args.adapter) if args.adapter else None,
                   "summary": summary, "predictions": rows}, f, indent=2)
        f.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
