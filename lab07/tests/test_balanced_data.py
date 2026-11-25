import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from balanced_data import build_cases, layout_counts, original_build_cases


class BalancedDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = original_build_cases("train")[0]
        cls.balanced = build_cases("train")[0]

    def test_only_training_rewrites_change(self):
        self.assertEqual(len(self.balanced), 3600)
        self.assertEqual(len(self.original), len(self.balanced))
        rewrites = 0
        for before, after in zip(self.original, self.balanced):
            self.assertEqual((before.id, before.group_id, before.suite, before.source),
                             (after.id, after.group_id, after.suite, after.source))
            if before.suite == "challenge":
                self.assertNotEqual(before.question, after.question)
                self.assertEqual(before.target["op"], after.target["op"])
                rewrites += 1
            else:
                self.assertEqual(before, after)
        self.assertEqual(rewrites, 1500)

    def test_operand_and_reference_positions_vary_within_every_operation(self):
        counts = layout_counts(self.balanced)
        self.assertEqual(len(counts), 6)
        for operation, layouts in counts.items():
            with self.subTest(operation=operation):
                self.assertEqual(sum(layouts.values()), 250)
                self.assertEqual(len(layouts), 2 if operation == "flow_per_hour" else 6)
                self.assertLessEqual(max(layouts.values()) - min(layouts.values()), 1)

    def test_neither_holdout_enters_training(self):
        groups = {case.group_id for case in self.balanced}
        questions = {" ".join(case.question.casefold().split()) for case in self.balanced}
        for split in ("validation", "test"):
            holdout = original_build_cases(split)[0]
            self.assertTrue(groups.isdisjoint(case.group_id for case in holdout))
            self.assertTrue(questions.isdisjoint(" ".join(case.question.casefold().split()) for case in holdout))
            with self.assertRaises(ValueError):
                build_cases(split)


if __name__ == "__main__":
    unittest.main()
