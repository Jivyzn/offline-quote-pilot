from collections import UserDict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from lab03_utils import (
    build_training_example, diagnostic_views, probe_answer_matches,
    require_token_ids, separate_qwen_final, strip_single_json_fence,
)
from train_lora import load_training_rows, pad_examples


EXPECTED = [
    {"product": "motor", "quantity": None, "voltage_v": 220, "missing_details": ["quantity"]},
    {"product": "pump", "quantity": 206, "voltage_v": 9, "missing_details": []},
    {"product": "pump", "quantity": 123, "voltage_v": 230, "missing_details": ["required flow rate"]},
]
PREDICTED = [
    {"product": "pump", "quantity": None, "voltage_v": 220, "missing_details": ["required_flow_rate"]},
    {"product": "pump", "quantity": 206, "voltage_v": 9, "missing_details": ["required_flow_rate"]},
    {"product": "pump", "quantity": 123, "voltage_v": 230, "missing_details": ["required_flow_rate"]},
]


class DiagnosticTests(unittest.TestCase):
    def test_user_failures_keep_strict_failure_and_only_third_is_repaired(self):
        for index, (expected, predicted) in enumerate(zip(EXPECTED, PREDICTED)):
            raw = "```json\n" + json.dumps(predicted) + "\n```"
            result = diagnostic_views(raw, expected)
            self.assertFalse(result["strict"]["json_valid"])
            self.assertTrue(result["without_fence"]["json_valid"])
            self.assertFalse(result["without_fence"]["schema_valid"])
            self.assertEqual(result["without_fence_and_known_alias"]["exact_match"], index == 2)
            self.assertEqual(predicted["missing_details"], ["required_flow_rate"])

    def test_does_not_guess_json_from_surrounding_prose(self):
        self.assertFalse(strip_single_json_fence('Here you go: ```json\n{}\n```')[1])
        self.assertFalse(strip_single_json_fence('```json\n{}\n```\nExtra commentary')[1])

    def test_does_not_repair_unknown_alias_or_quoted_voltage(self):
        predicted = {**EXPECTED[2], "voltage_v": "230", "missing_details": ["flow"]}
        result = diagnostic_views(json.dumps(predicted), EXPECTED[2])
        self.assertEqual(result["known_alias_replacements"], 0)
        self.assertFalse(result["without_fence_and_known_alias"]["schema_valid"])

    def test_rescorer_integration_preserves_original_files(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "predictions.jsonl"
            text = "".join(json.dumps({
                "id": f"validation-{i}", "enquiry": "Example", "expected": expected,
                "response": "```json\n" + json.dumps(predicted) + "\n```",
            }) + "\n" for i, (expected, predicted) in enumerate(zip(EXPECTED, PREDICTED)))
            source.write_text(text, encoding="utf-8")
            metrics = directory / "metrics.json"
            metrics.write_text('{"percentages":{"exact_match":0}}', encoding="utf-8")
            original_metrics = metrics.read_bytes()
            result = subprocess.run(
                [sys.executable, str(root / "rescore_run.py"), "--run", str(directory)],
                cwd=root, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(next(directory.glob("diagnostics-*.json")).read_text(encoding="utf-8"))
            self.assertEqual(report["strict_saved_output"]["percentages"]["json_valid"], 0)
            self.assertEqual(report["diagnostic_without_markdown_fence"]["percentages"]["json_valid"], 100)
            self.assertEqual(report["diagnostic_without_fence_and_with_known_alias"]["percentages"]["exact_match"], 33.33)
            self.assertEqual(len(report["remaining_content_failures"]), 2)
            self.assertEqual(source.read_text(encoding="utf-8"), text)
            self.assertEqual(metrics.read_bytes(), original_metrics)


class FakeTokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.kwargs = kwargs
        return UserDict({"input_ids": [11, 12, 13], "attention_mask": [1, 1, 1]})

    def encode(self, text, **kwargs):
        self.target = text
        return [21, 22]

    def convert_tokens_to_ids(self, token):
        return 7 if token == "</think>" else -1

    def decode(self, ids, **kwargs):
        return " ".join(str(token) for token in ids)


class TrainingLabelTests(unittest.TestCase):
    def test_mask_matches_inference_prefix_and_supervises_answer_eos(self):
        tokenizer = FakeTokenizer()
        row = {"id": "train-1", "enquiry": "Need pumps", "expected": EXPECTED[2]}
        example = build_training_example(tokenizer, row)
        self.assertEqual(example["input_ids"], [11, 12, 13, 21, 22, 99])
        self.assertEqual(example["labels"], [-100, -100, -100, 21, 22, 99])
        self.assertEqual([message["role"] for message in tokenizer.messages], ["system", "user"])
        self.assertFalse(tokenizer.kwargs["enable_thinking"])
        self.assertTrue(tokenizer.kwargs["add_generation_prompt"])
        self.assertTrue(tokenizer.kwargs["return_dict"])
        self.assertEqual(json.loads(tokenizer.target), EXPECTED[2])

    def test_mapping_iteration_reproduces_old_string_key_bug(self):
        tokenizer = FakeTokenizer()
        encoded = tokenizer.apply_chat_template([])
        self.assertEqual(list(encoded), ["input_ids", "attention_mask"])
        row = {"id": "train-1", "enquiry": "Need pumps", "expected": EXPECTED[2]}
        prepared = build_training_example(tokenizer, row)
        self.assertTrue(all(type(token) is int for token in prepared["input_ids"]))
        self.assertEqual(prepared["prompt_tokens"], 3)

    def test_text_and_nested_token_ids_are_rejected(self):
        for invalid in (["input_ids", "attention_mask"], [[11, 12]], [11, "12"], [True], [-1], [], "11 12", {"input_ids": [11]}):
            with self.subTest(value=invalid):
                with self.assertRaises(ValueError):
                    require_token_ids(invalid, "Prompt input_ids")

    def test_malformed_chat_output_is_rejected_before_training(self):
        class MissingIDs(FakeTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                return {"attention_mask": [1, 1]}
        row = {"id": "train-1", "enquiry": "Need pumps", "expected": EXPECTED[2]}
        with self.assertRaisesRegex(ValueError, "containing input_ids"):
            build_training_example(MissingIDs(), row)

    def test_non_integer_answer_ids_are_rejected(self):
        class TextAnswer(FakeTokenizer):
            def encode(self, text, **kwargs):
                return ["answer"]
        row = {"id": "train-1", "enquiry": "Need pumps", "expected": EXPECTED[2]}
        with self.assertRaisesRegex(ValueError, "Answer input_ids"):
            build_training_example(TextAnswer(), row)

    def test_padding_is_ignored_even_when_pad_and_eos_share_id(self):
        batch = pad_examples([
            {"input_ids": [11, 21, 99], "labels": [-100, 21, 99], "case_id": "a"},
            {"input_ids": [11, 99], "labels": [-100, 99], "case_id": "b"},
        ], 99)
        self.assertEqual(batch["input_ids"][1], [11, 99, 99])
        self.assertEqual(batch["labels"][1], [-100, 99, -100])
        self.assertEqual(batch["attention_mask"][1], [1, 1, 0])

    def test_loader_rejects_validation_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text(json.dumps({"id": "validation-1", "enquiry": "x", "expected": EXPECTED[2]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "training split only"):
                load_training_rows(path)


class ThinkingProtocolTests(unittest.TestCase):
    def test_final_answer_starts_after_last_thinking_end(self):
        result = separate_qwen_final([1, 7, 2, 7, 30, 31], FakeTokenizer(), True)
        self.assertEqual(result["final_answer"], "30 31")
        self.assertEqual(result["thinking_tokens"], 4)

    def test_truncated_thinking_is_not_graded_as_final(self):
        result = separate_qwen_final([1, 2, 3], FakeTokenizer(), True)
        self.assertFalse(result["final_channel_found"])
        self.assertEqual(result["final_answer"], "")

    def test_direct_mode_uses_all_answer_tokens(self):
        result = separate_qwen_final([30, 31], FakeTokenizer(), False)
        self.assertEqual(result["final_answer"], "30 31")

    def test_numerically_equal_answer_accepts_integer_or_float(self):
        self.assertTrue(probe_answer_matches({"answer": 276.0, "unit": "L/min"}, 276, "L/min"))

    def test_wrong_unit_boolean_and_unjustified_null_fail(self):
        self.assertFalse(probe_answer_matches({"answer": 276, "unit": "L/s"}, 276, "L/min"))
        self.assertFalse(probe_answer_matches({"answer": True, "unit": "pumps"}, 1, "pumps"))
        self.assertFalse(probe_answer_matches({"unit": ""}, None, ""))
        self.assertTrue(probe_answer_matches({"answer": None, "unit": ""}, None, ""))


if __name__ == "__main__":
    unittest.main()
