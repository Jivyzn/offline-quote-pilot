from collections import Counter
from decimal import Decimal
import json
import unittest

from evaluate_planner import score_plan
from indexed_plan import execute_selection, mark_question
from planner_data import ABSTAIN, build_cases


class SelectionTests(unittest.TestCase):
    def test_number_labels_follow_occurrences_and_exact_decimal_values(self):
        marked = mark_question("Ticket 6082. ZAR 513.50 per item; order 60 items.")
        self.assertEqual(marked.text, "Ticket 6082 [N1]. ZAR 513.50 [N2] per item; order 60 [N3] items.")
        outcome = execute_selection('{"op":"total_cost","a":"N3","b":"N2"}', marked)
        self.assertEqual(outcome.status, "computed")
        self.assertEqual(json.loads(outcome.answer, parse_float=Decimal)["answer"], Decimal("30810.00"))

    def test_no_raw_operands_or_unused_labels(self):
        marked = mark_question("Need 499 L/min. Each pump supplies 83 L/min.")
        raw_amounts = execute_selection('{"op":"min_pumps","a":499,"b":83}', marked)
        unknown = execute_selection('{"op":"min_pumps","a":"N1","b":"N9"}', marked)
        self.assertEqual(raw_amounts.status, "invalid_selection")
        self.assertEqual(unknown.status, "unknown_label")
        self.assertIsNone(raw_amounts.answer)
        self.assertIsNone(unknown.answer)

    def test_equal_numbers_can_have_distinct_roles(self):
        marked = mark_question("15 pumps, each at 15 L/min. Their flows add.")
        correct = execute_selection('{"op":"total_flow","a":"N1","b":"N2"}', marked)
        duplicate = execute_selection('{"op":"total_flow","a":"N1","b":"N1"}', marked)
        self.assertEqual(json.loads(correct.answer)["answer"], 225)
        self.assertEqual(duplicate.status, "invalid_selection")

    def test_provided_fake_marker_and_negative_numerals_are_not_choices(self):
        marked = mark_question("Marker [N42]. Readings −13 and -44. Count 2.")
        self.assertIn("(N42)", marked.text)
        self.assertEqual(marked.values, {"N1": Decimal("2")})

    def test_abstention_is_explicit_and_duplicate_keys_are_rejected(self):
        marked = mark_question("Need a total for 12 items, no price.")
        status = execute_selection(json.dumps(ABSTAIN), marked)
        bad = execute_selection('{"op":null,"op":null,"a":null,"b":null}', marked)
        self.assertEqual(status.status, "abstained")
        self.assertIsNone(status.answer)
        self.assertEqual(bad.status, "invalid_selection")


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, _, _, _ = build_cases("train")
        cls.validation, _, _, grader = build_cases("validation")
        cls.grade = staticmethod(grader)

    def test_rewrite_groups_stay_in_their_split(self):
        self.assertEqual(Counter(c.suite for c in self.train),
                         {"standard": 1500, "challenge": 1500, "abstention": 600})
        self.assertEqual(Counter(c.suite for c in self.validation),
                         {"standard": 100, "challenge": 100, "abstention": 24})
        self.assertFalse({c.group_id for c in self.train} & {c.group_id for c in self.validation})
        self.assertFalse({c.question for c in self.train} & {c.question for c in self.validation})
        val_groups = Counter(c.group_id for c in self.validation if c.source)
        self.assertTrue(all(count == 2 for count in val_groups.values()))

    def test_all_known_reference_answers_are_returned_exactly(self):
        for case in self.validation:
            row = score_plan(case, mark_question(case.question), json.dumps(case.target), self.grade)
            self.assertTrue(row["task_pass"] and row["selection_matches"], case.id)

    def test_valid_but_reversed_labels_do_not_pass(self):
        case = next(c for c in self.validation if c.suite == "challenge" and
                    c.target["op"] == "min_pumps" and c.source["scenario"]["need"] > c.source["scenario"]["rate"])
        wrong = {**case.target, "a": case.target["b"], "b": case.target["a"]}
        row = score_plan(case, mark_question(case.question), json.dumps(wrong), self.grade)
        self.assertEqual(row["status"], "computed")
        self.assertFalse(row["task_pass"])
        self.assertFalse(row["selection_matches"])

    def test_only_correct_missing_information_abstention_passes(self):
        case = next(c for c in self.validation if c.suite == "abstention")
        row = score_plan(case, mark_question(case.question), '{"op":"flow_per_hour","a":"N1","b":null}', self.grade)
        self.assertEqual(row["status"], "computed")
        self.assertFalse(row["task_pass"])


if __name__ == "__main__":
    unittest.main()
