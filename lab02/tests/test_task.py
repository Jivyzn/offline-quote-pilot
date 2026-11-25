import json
import unittest

from task import score_response


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.expected = {
            "product": "pump", "quantity": 6, "voltage_v": 12,
            "missing_details": ["required flow rate"],
        }

    def grade(self, **changes):
        return score_response(json.dumps({**self.expected, **changes}), self.expected)

    def test_correct_object(self):
        self.assertTrue(self.grade()["exact_match"])

    def test_markdown_is_not_raw_json(self):
        raw = "```json\n" + json.dumps(self.expected) + "\n```"
        self.assertFalse(score_response(raw, self.expected)["json_valid"])

    def test_quoted_voltage_fails_schema(self):
        result = self.grade(voltage_v="12")
        self.assertTrue(result["json_valid"])
        self.assertFalse(result["schema_valid"])
        self.assertFalse(result["field_correct"]["voltage_v"])

    def test_boolean_is_not_quantity(self):
        result = self.grade(quantity=True)
        self.assertFalse(result["schema_valid"])

    def test_float_is_not_integer_quantity(self):
        self.assertFalse(self.grade(quantity=6.0)["schema_valid"])

    def test_numeric_voltage_accepts_decimal_type(self):
        self.assertTrue(self.grade(voltage_v=12.0)["exact_match"])

    def test_unknown_extra_key_fails(self):
        self.assertFalse(self.grade(price=100)["schema_valid"])

    def test_missing_key_does_not_equal_null(self):
        expected = {**self.expected, "quantity": None, "missing_details": ["quantity", "required flow rate"]}
        prediction = {key: value for key, value in expected.items() if key != "quantity"}
        self.assertFalse(score_response(json.dumps(prediction), expected)["exact_match"])

    def test_missing_details_order_is_ignored(self):
        expected = {**self.expected, "quantity": None, "missing_details": ["quantity", "required flow rate"]}
        prediction = {**expected, "missing_details": ["required flow rate", "quantity"]}
        self.assertTrue(score_response(json.dumps(prediction), expected)["exact_match"])

    def test_duplicate_missing_detail_fails(self):
        self.assertFalse(self.grade(missing_details=["required flow rate", "required flow rate"])["schema_valid"])

    def test_non_json_nan_is_rejected(self):
        raw = '{"product":"pump","quantity":6,"voltage_v":NaN,"missing_details":[]}'
        self.assertFalse(score_response(raw, self.expected)["json_valid"])

    def test_duplicate_json_key_is_rejected(self):
        raw = '{"product":"pump","quantity":6,"quantity":7,"voltage_v":12,"missing_details":[]}'
        self.assertFalse(score_response(raw, self.expected)["json_valid"])

    def test_omitted_flow_requirement_is_a_semantic_error(self):
        result = self.grade(missing_details=[])
        self.assertTrue(result["schema_valid"])
        self.assertFalse(result["exact_match"])

    def test_very_large_integer_does_not_crash_scoring(self):
        result = self.grade(voltage_v=10 ** 400)
        self.assertTrue(result["json_valid"])
        self.assertFalse(result["exact_match"])

    def test_nested_invalid_missing_detail_does_not_crash(self):
        self.assertFalse(self.grade(missing_details=[{"field": "quantity"}])["schema_valid"])


if __name__ == "__main__":
    unittest.main()
