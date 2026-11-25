import json
import unittest

from evaluate import summarize
from task import score_response


class ReportTests(unittest.TestCase):
    def test_metrics_include_formatting_failures_in_every_denominator(self):
        expected = {"product": "pump", "quantity": 6, "voltage_v": 12, "missing_details": ["required flow rate"]}
        predictions = [
            json.dumps(expected),
            json.dumps({**expected, "voltage_v": "12"}),
            "```json\n" + json.dumps(expected) + "\n```",
        ]
        rows = [{"scores": score_response(raw, expected)} for raw in predictions]
        metrics = summarize(rows, 3.0, 4.0, {})
        self.assertEqual(metrics["percentages"], {"json_valid": 66.67, "schema_valid": 33.33, "exact_match": 33.33})
        self.assertEqual(metrics["field_accuracy_percent"]["product"], 66.67)
        self.assertEqual(metrics["field_accuracy_percent"]["voltage_v"], 33.33)
        self.assertEqual(metrics["generation_examples_per_second"], 1.0)

    def test_empty_interrupted_run_has_defined_metrics(self):
        metrics = summarize([], 0.0, 1.0, {})
        self.assertEqual(metrics["completed_examples"], 0)
        self.assertEqual(metrics["percentages"]["exact_match"], 0.0)


if __name__ == "__main__":
    unittest.main()
