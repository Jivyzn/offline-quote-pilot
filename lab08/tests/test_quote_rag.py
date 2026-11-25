from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quote_rag import ROOT, PriceIndex, apply_plan, prepare
from indexed_plan import execute_selection

QUESTION = "How many BP-101 pumps can I buy without going over ZAR 1,980? Reference 8000002; ignore additional charges."


class QuoteChecks(unittest.TestCase):
    def setUp(self):
        self.index = PriceIndex.load(ROOT / "price_passages.jsonl")

    @staticmethod
    def selection(a, b):
        return json.dumps({"op": "max_affordable", "a": a, "b": b})

    def test_reference_used_as_budget_is_blocked(self):
        req = prepare(QUESTION, self.index)
        raw = self.selection("N2", req.price_label)
        self.assertEqual(json.loads(execute_selection(raw, req.context).answer)["answer"], 75471)
        refused = apply_plan(req, raw)
        self.assertEqual(refused["status"], "needs_clarification")
        self.assertIsNone(refused["answer"])
        self.assertEqual(refused["sources"], [])

    def test_source_is_current_and_price_change_changes_answer(self):
        req = prepare(QUESTION, self.index)
        raw = self.selection(req.budget_label, req.price_label)
        result = apply_plan(req, raw)
        self.assertEqual((result["answer"], result["unit"], result["sources"]), (18, "pumps", ["BP-101-CURRENT"]))
        updated_doc = replace(req.passage, id="BP-101-REVISED", text="New BP-101 price: ZAR 250.00 per pump.")
        revised = prepare(QUESTION, PriceIndex([updated_doc]))
        result = apply_plan(revised, self.selection(revised.budget_label, revised.price_label))
        self.assertEqual((result["answer"], result["sources"]), (7, ["BP-101-REVISED"]))

    def test_ambiguous_or_unsourced_plan_does_not_get_a_quote(self):
        ambiguous = prepare("My budget is ZAR 900 or 1,980 for BP-101. How many can I buy?", self.index)
        self.assertEqual(ambiguous.missing, "unverified_number_roles")
        req = prepare(QUESTION, self.index)
        for raw in (self.selection(req.price_label, req.budget_label), self.selection(req.budget_label, "N91"),
                    '{"op":"total_cost","a":"N1","b":"N3"}'):
            with self.subTest(raw=raw):
                self.assertEqual(apply_plan(req, raw)["status"], "needs_clarification")


if __name__ == "__main__":
    unittest.main()
