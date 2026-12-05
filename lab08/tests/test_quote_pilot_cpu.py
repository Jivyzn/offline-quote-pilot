import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "quote_pilot.py"
sys.path.insert(0, str(SCRIPT.parent))
from quote_pilot import DEMO_CATALOG, PriceIndex, quote, review
from quote_rag import PricePassage


class CpuPilotChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = PriceIndex.load(DEMO_CATALOG)

    def test_exact_cents_and_source(self):
        for budget, expected in (("2,987.99", 11), ("2988", 12), ("0.00", 0), ("3071.00", 12)):
            with self.subTest(budget=budget):
                result = quote("bp-106", budget, self.catalog)
                self.assertEqual((result["status"], result["answer"], result["unit_price_zar"], result["sources"]),
                                 ("quoted", expected, "249.00", ["BP-106-CURRENT"]))

    def test_incomplete_or_conflicting_catalog_stops_quote(self):
        expected = {"BP-801": "no_current_price_sheet", "BP-802": "multiple_current_price_sheets",
                    "BP-803": "need_one_verified_unit_price"}
        for sku, reason in expected.items():
            with self.subTest(sku=sku):
                result = quote(sku, "3071", self.catalog)
                self.assertEqual((result["status"], result["answer"], result["sources"], result["reason"]),
                                 ("needs_clarification", None, [], reason))

    def test_malformed_typed_values_are_rejected(self):
        for budget in ("-1", "1e3", "1,23.00", "3.141", "nan", "1000000000.01"):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                quote("BP-106", budget, self.catalog)
        with self.assertRaises(ValueError):
            quote("BP-106 or BP-107", "3071", self.catalog)

    def test_review_stays_draft_or_clarification(self):
        good = "Please give the highest whole quantity of BP-106 before extras. Our budget is ZAR 3071.00."
        draft = review(good, self.catalog)
        self.assertEqual((draft["status"], draft["answer"], draft["sources"]), ("draft", 12, ["BP-106-CURRENT"]))
        for message in ("We can spend up to ZAR 3071.00 on BP-106. Can these ship by Thursday?",
                        "What is the subtotal for six BP-106 pumps? Our budget is ZAR 3071.00.",
                        f"{good} Also, what is the delivery window?", f"{good} Don't quote yet."):
            with self.subTest(message=message):
                blocked = review(message, self.catalog)
                self.assertEqual((blocked["status"], blocked["answer"], blocked["sources"]),
                                 ("needs_clarification", None, []))

    def test_zero_price_cannot_produce_a_quote_or_draft(self):
        catalog = PriceIndex([PricePassage("bad-price", "BP-106", True, "ZAR 0.00 per pump.")])
        explicit = quote("BP-106", "3071", catalog)
        draft = review("How many BP-106 pumps can I buy? My budget is ZAR 3071.00.", catalog)
        for result in (explicit, draft):
            self.assertEqual((result["status"], result["answer"], result["reason"]),
                             ("needs_clarification", None, "invalid_affordability_values"))

    def test_cli_runs_with_only_python_standard_library(self):
        output = subprocess.check_output([sys.executable, "-S", str(SCRIPT), "quote", "--sku", "BP-106",
                                          "--budget-zar", "3071.00"], text=True)
        result = json.loads(output)
        self.assertEqual((result["status"], result["answer"]), ("quoted", 12))


if __name__ == "__main__":
    unittest.main()
