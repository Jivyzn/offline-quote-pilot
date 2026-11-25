from decimal import Decimal, localcontext
import json
import unittest

from calculator import parse_plan, run_plan
from evaluate_calculator import evaluate_output, lab_rows, reference_plan, summarize


class CalculatorTests(unittest.TestCase):
    def answer(self, raw_plan, enquiry=None):
        _, status, raw_answer, error = run_plan(raw_plan, enquiry)
        self.assertEqual(status, "computed", error)
        return json.loads(raw_answer, parse_float=Decimal)

    def test_round_up_and_down_on_opposite_sides_of_boundary(self):
        self.assertEqual(self.answer('{"op":"min_pumps","a":499,"b":83}')["answer"], 7)
        self.assertEqual(self.answer('{"op":"max_affordable","a":3268,"b":234}')["answer"], 13)
        self.assertEqual(self.answer('{"op":"min_pumps","a":498,"b":83}')["answer"], 6)
        self.assertEqual(self.answer('{"op":"min_pumps","a":0.7,"b":0.1}')["answer"], 7)

    def test_money_remains_exact_even_with_large_inputs(self):
        with localcontext() as context:
            context.prec = 6
            result = self.answer('{"op":"total_cost","a":999999999,"b":999999999.99}')
        self.assertEqual(result["answer"], Decimal("999999998990000000.01"))
        self.assertEqual(self.answer('{"op":"total_cost","a":7987,"b":619.75}')["answer"], Decimal("4949943.25"))

    def test_rate_conversion_and_completed_order(self):
        result = self.answer('{"op":"flow_per_hour","a":7.25,"b":null}')
        self.assertEqual((result["answer"], result["unit"]), (435, "L/hour"))
        self.assertEqual(self.answer('{"op":"remaining_items","a":8,"b":8}')["answer"], 0)

    def test_invalid_requests_never_run_calculation(self):
        invalid = (
            '{"op":"min_pumps","a":499,"b":0}',
            '{"op":"min_pumps","a":499,"a":500,"b":83}',
            '{"op":"min_pumps","a":true,"b":83}',
            '{"op":"min_pumps","a":"499","b":83}',
            '{"op":"min_pumps","a":499,"b":NaN}',
            '{"op":"min_pumps","a":499,"b":1e-100000}',
            '{"op":"total_cost","a":2.5,"b":11}',
            '{"op":"total_cost","a":2,"b":11.001}',
            '{"op":"remaining_items","a":2,"b":3}',
            '{"op":"flow_per_hour","a":10,"b":60}',
            '{"op":"bad","a":13,"b":99}',
            '{"op":null,"a":3,"b":null}',
            '```json\n{"op":"min_pumps","a":499,"b":83}\n```',
        )
        for raw in invalid:
            with self.subTest(raw=raw):
                _, status, answer, _ = run_plan(raw)
                self.assertEqual(status, "invalid_plan")
                self.assertIsNone(answer)

    def test_guard_accepts_literal_amounts_but_rejects_invented_operands(self):
        self.answer('{"op":"max_affordable","a":1250.50,"b":300}', "Budget: ZAR 1,250.50. Unit price: ZAR 300.")
        _, state, output, _ = run_plan('{"op":"min_pumps","a":499,"b":82}', "Need 499 L/min. Each supplies 83 L/min.")
        self.assertEqual(state, "ungrounded_operands")
        self.assertIsNone(output)

    def test_unsupported_or_insufficient_is_an_abstention(self):
        _, state, output, _ = run_plan('{"op":null,"a":null,"b":null}', "I need a quote.")
        self.assertEqual(state, "abstained")
        self.assertIsNone(output)


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, _, grader = lab_rows("validation")
        cls.grade = staticmethod(grader)

    def test_original_100_questions_match_when_given_verified_reference_operands(self):
        outcomes = [evaluate_output(reference_plan(row).to_json(), row, self.grade) for row in self.rows]
        self.assertEqual(len(outcomes), 100)
        self.assertEqual(len({record["operation"] for record in outcomes}), 6)
        self.assertTrue(all(record["task_pass"] and record["plan_matches"] for record in outcomes))

    def test_runtime_output_does_not_change_with_the_gold_answer(self):
        row = self.rows[0]
        raw = reference_plan(row).to_json()
        original = evaluate_output(raw, row, self.grade)
        changed = {**row, "expected": {**row["expected"], "answer": -1}}
        rescored = evaluate_output(raw, changed, self.grade)
        self.assertEqual(original["final_answer"], rescored["final_answer"])
        self.assertFalse(rescored["task_pass"])

    def test_reversed_operands_can_pass_literal_guard_and_still_fail(self):
        row = next(r for r in self.rows if r["scenario"]["kind"] == "pump_count"
                   and r["scenario"]["need"] > r["scenario"]["rate"])
        gold = reference_plan(row)
        wrong = parse_plan(gold.to_json())
        reversed_plan = type(wrong)(wrong.op, wrong.b, wrong.a)
        record = evaluate_output(reversed_plan.to_json(), row, self.grade)
        self.assertEqual(record["status"], "computed")
        self.assertFalse(record["plan_matches"])
        self.assertFalse(record["task_pass"])

    def test_paired_summary_distinguishes_fixes_from_regressions(self):
        sample = [
            {"group_id": str(i), "operation": "total_cost", "status": "computed",
             "plan_matches": after, "task_pass": after}
            for i, after in enumerate((True, False, True, False))
        ]
        report = summarize(sample, {"0": True, "1": True, "2": False, "3": False})
        self.assertEqual(report["all"]["paired_comparison"], {
            "both_passed": 1, "calculator_only": 1, "previous_only": 1, "neither_passed": 1,
        })


if __name__ == "__main__":
    unittest.main()
