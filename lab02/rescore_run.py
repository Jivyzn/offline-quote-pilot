"""Separate formatting/label failures from content errors in an existing run."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from evaluate import summarize
from lab03_utils import diagnostic_views


def compact_metrics(rows):
    metrics = summarize(rows, 0.0, 0.0, {})
    return {key: metrics[key] for key in ("completed_examples", "correct_counts", "percentages", "field_accuracy_percent")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Existing evaluation run directory.")
    args = parser.parse_args()
    source = args.run / "predictions.jsonl"
    if not source.is_file():
        parser.error("No predictions.jsonl found in the selected run directory.")
    views = {name: [] for name in ("strict", "without_fence", "without_fence_and_known_alias")}
    totals = Counter()
    samples = []
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            result = diagnostic_views(row["response"], row["expected"])
            for name in views:
                views[name].append({"scores": result[name]})
            totals["single_markdown_fences_removed"] += result["fence_removed"]
            totals["known_alias_replacements"] += result["known_alias_replacements"]
            if not result["without_fence_and_known_alias"]["exact_match"] and len(samples) < 3:
                samples.append({
                    "id": row["id"],
                    "enquiry": row["enquiry"],
                    "expected": row["expected"],
                    "original_response": row["response"],
                    "diagnostic_parsed": result["without_fence_and_known_alias"]["parsed"],
                })
    output = {
        "notice": "Secondary diagnostics only. Original predictions and strict benchmark files are unchanged.",
        "source_run": str(args.run),
        "changes_counted": dict(totals),
        "strict_saved_output": compact_metrics(views["strict"]),
        "diagnostic_without_markdown_fence": compact_metrics(views["without_fence"]),
        "diagnostic_without_fence_and_with_known_alias": compact_metrics(views["without_fence_and_known_alias"]),
        "alias_rule": "Diagnostic only: required_flow_rate -> required flow rate. No field values are otherwise corrected.",
        "remaining_content_failures": samples,
    }
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = args.run / f"diagnostics-{timestamp}.json"
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    print("\nDiagnostics saved to:", path)


if __name__ == "__main__":
    main()
