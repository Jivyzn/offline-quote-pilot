from collections import Counter, UserDict
import importlib.util
import json
import unittest

from common import ROOT, audit_data, build_training_example, load_rows, prompt_messages, score_final, separate_qwen_final, target_text
from evaluate_mixed import summary


def numeric_row():
    return {"id": "train-check", "task": "arithmetic", "thinking": False, "enquiry": "Calculate a total.",
            "rationale": "7 * 11 = 77 L/min.",
            "expected": {"answer": 77, "unit": "L/min", "explanation": "7 * 11 = 77 L/min."}}


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.row = numeric_row()

    def score(self, **changes):
        return score_final(json.dumps({**self.row["expected"], **changes}), self.row)

    def test_correct_value_and_unit(self):
        self.assertTrue(self.score()["task_pass"])
        self.assertTrue(self.score(answer=77.0)["task_pass"])

    def test_correct_number_with_wrong_unit_fails(self):
        result = self.score(unit="pumps")
        self.assertTrue(result["answer_correct"])
        self.assertFalse(result["task_pass"])

    def test_null_and_literal_empty_string_are_different(self):
        self.row["expected"] = {"answer": None, "unit": "", "explanation": "The price is missing."}
        self.assertTrue(self.score()["task_pass"])
        self.assertFalse(self.score(unit="empty string")["task_pass"])
        self.assertFalse(self.score(unit=None)["schema_valid"])
        omitted = score_final('{"unit":"","explanation":"The price is missing."}', self.row)
        self.assertFalse(omitted["answer_correct"])

    def test_neither_is_a_decision_not_missing_information(self):
        self.row["expected"] = {"answer": "neither", "unit": "", "explanation": "Both fail a known requirement."}
        self.assertTrue(self.score()["task_pass"])
        self.assertFalse(self.score(answer=None)["task_pass"])

    def test_booleans_infinity_and_huge_wrong_values_do_not_pass_or_crash(self):
        self.assertFalse(self.score(answer=True)["schema_valid"])
        self.assertFalse(self.score(answer=float("inf"))["json_valid"])
        self.assertFalse(self.score(answer=10**400)["task_pass"])

    def test_schema_rejects_missing_explanation_and_extra_fields(self):
        self.assertFalse(self.score(explanation=None)["schema_valid"])
        self.assertFalse(self.score(explanation=" ")["schema_valid"])
        self.assertFalse(self.score(extra=1)["schema_valid"])

    def test_duplicate_keys_and_markdown_are_not_repaired(self):
        self.assertFalse(score_final('{"answer":77,"answer":78,"unit":"L/min","explanation":"x"}', self.row)["json_valid"])
        self.assertFalse(score_final("```json\n" + json.dumps(self.row["expected"]) + "\n```", self.row)["json_valid"])

    def test_citations_are_required_and_unknown_source_ids_fail(self):
        self.row.update(available_sources=["[D1]", "[D2]"], required_sources=["[D1]", "[D2]"])
        self.assertFalse(self.score()["task_pass"])
        self.assertTrue(self.score(explanation="Both passages support this. [D1] [D2]")["task_pass"])
        self.assertFalse(self.score(explanation="[D1] [D2] [D99]")["task_pass"])

    def test_reasons_are_not_claimed_to_be_semantically_verified(self):
        # This deliberately passes: the report documents that explanation truth needs review.
        self.assertTrue(self.score(explanation="An arbitrary nonempty string.")["task_pass"])


class FakeTokenizer:
    eos_token_id = 999999

    def apply_chat_template(self, messages, **kwargs):
        self.messages, self.kwargs = messages, kwargs
        return UserDict({"input_ids": [11, 12], "attention_mask": [1, 1]})

    def encode(self, text, **kwargs):
        return [ord(character) + 100 for character in text]


class ProtocolTests(unittest.TestCase):
    def test_direct_target_is_only_final_json(self):
        row = numeric_row()
        self.assertEqual(json.loads(target_text(row)), row["expected"])

    def test_thinking_target_has_a_short_worked_solution_and_separate_final(self):
        row = {**numeric_row(), "thinking": True}
        text = target_text(row)
        self.assertTrue(text.startswith("<think>\n7 * 11"))
        final = text.split("</think>\n\n", 1)[1]
        self.assertEqual(json.loads(final), row["expected"])

    def test_both_modes_supervise_completion_and_eos_not_prompt(self):
        for thinking in (False, True):
            row = {**numeric_row(), "thinking": thinking}
            tokenizer = FakeTokenizer()
            example = build_training_example(tokenizer, row)
            self.assertEqual(example["labels"][:2], [-100, -100])
            self.assertEqual(example["labels"][2:], example["input_ids"][2:])
            self.assertEqual(example["labels"][-1], tokenizer.eos_token_id)
            self.assertEqual(tokenizer.kwargs["enable_thinking"], thinking)
            self.assertTrue(tokenizer.kwargs["return_dict"])
            self.assertEqual([message["role"] for message in tokenizer.messages], ["system", "user"])


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {split: load_rows(ROOT / "data" / f"{split}.jsonl") for split in ("train", "validation", "test")}

    def test_full_audit_and_task_counts(self):
        report = audit_data()
        self.assertEqual(report["train"]["examples"], 12000)
        self.assertEqual(report["train"]["thinking_examples"], 3000)
        self.assertEqual(report["validation"]["examples"], 600)
        self.assertEqual(report["test"]["examples"], 600)

    def test_direct_thinking_copies_stay_in_one_split(self):
        groups = {}
        for split, rows in self.data.items():
            for row in rows:
                group = groups.setdefault(row["group_id"], {"split": split, "modes": []})
                self.assertEqual(group["split"], split)
                group["modes"].append(row["thinking"])
        for group in groups.values():
            if any(group["modes"]):
                self.assertEqual(sorted(group["modes"]), [False, True])

    def test_flow_pairs_hold_the_enquiry_fixed_and_flip_only_the_flow_flag(self):
        for rows in self.data.values():
            pairs = {}
            for row in rows:
                if row["task"] == "flow_contrast":
                    pairs.setdefault(row["group_id"], []).append(row)
            for pair in pairs.values():
                self.assertEqual(len(pair), 2)
                absent = next(row for row in pair if not row["scenario"]["flow_present"])
                present = next(row for row in pair if row["scenario"]["flow_present"])
                self.assertTrue(present["enquiry"].startswith(absent["enquiry"]))
                self.assertEqual(absent["expected"]["missing_details"], ["required flow rate"])
                self.assertEqual(present["expected"]["missing_details"], [])
                for key in ("product", "quantity", "voltage_v"):
                    self.assertEqual(absent["expected"][key], present["expected"][key])

    def test_rounding_targets_satisfy_capacity_and_budget_inequalities(self):
        for rows in self.data.values():
            for row in rows:
                s, answer = row["scenario"], row["expected"].get("answer")
                if s.get("kind") == "pump_count":
                    self.assertGreaterEqual(answer * s["rate"], s["need"])
                    self.assertLess((answer - 1) * s["rate"], s["need"])
                elif s.get("kind") == "budget":
                    self.assertLessEqual(answer * s["price"], s["budget"])
                    self.assertGreater((answer + 1) * s["price"], s["budget"])

    def test_selection_labels_satisfy_every_requirement(self):
        for rows in self.data.values():
            for row in rows:
                s = row["scenario"]
                if s.get("kind") != "selection":
                    continue
                fits = [label for label, item in zip(("A", "B"), s["products"])
                        if item[0] == s["voltage"] and item[1] >= s["need"] and item[2]]
                expected = "both" if len(fits) == 2 else (fits[0] if fits else "neither")
                self.assertEqual(row["expected"]["answer"], expected)

    def test_missing_information_task_includes_known_fact_controls(self):
        answers = [row["expected"]["answer"] for row in self.data["train"] if row["task"] == "unknown"]
        self.assertTrue(any(answer is None for answer in answers))
        self.assertTrue(any(type(answer) in (int, float) for answer in answers))
        self.assertIn("yes", answers)
        self.assertIn("no", answers)

    def test_four_visible_teaching_probe_inputs_are_not_added_to_training(self):
        for row in self.data["train"]:
            s = row["scenario"]
            if s.get("kind") == "total_flow":
                self.assertNotEqual((s["n"], s["rate"]), (23, 12))
            if s.get("kind") == "pump_count":
                self.assertNotEqual((s["need"], s["rate"]), (150, 40))
            if s.get("kind") == "unknown_price":
                self.assertNotEqual(s["n"], 6)


@unittest.skipUnless(importlib.util.find_spec("transformers"), "Requires transformers and cached Qwen tokenizer.")
class QwenProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        try:
            cls.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
        except OSError as error:
            raise unittest.SkipTest("No cached Qwen tokenizer.") from error

    def test_real_qwen_roundtrip_and_prefix_alignment_in_both_modes(self):
        for thinking in (False, True):
            row = {**numeric_row(), "thinking": thinking}
            example = build_training_example(self.tokenizer, row)
            prefix_text = self.tokenizer.apply_chat_template(prompt_messages(row), tokenize=False,
                          add_generation_prompt=True, enable_thinking=thinking)
            prefix_ids = self.tokenizer.encode(prefix_text, add_special_tokens=False)
            self.assertEqual(example["input_ids"][:example["prompt_tokens"]], prefix_ids)
            decoded = self.tokenizer.decode(example["input_ids"][example["prompt_tokens"]:-1], skip_special_tokens=False)
            self.assertEqual(decoded, target_text(row))
            final = separate_qwen_final(example["input_ids"][example["prompt_tokens"]:-1], self.tokenizer, thinking)
            self.assertTrue(final["final_channel_found"])
            self.assertEqual(json.loads(final["final_answer"]), row["expected"])


if __name__ == "__main__":
    unittest.main()
