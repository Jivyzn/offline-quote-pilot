"""Retrieve the current price passage for one pump SKU and verify a quote plan."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "lab06"))
from indexed_plan import MarkedQuestion, execute_selection, mark_question

SKU = re.compile(r"(?<![\w-])BP-[0-9]{3}(?![\w-])", re.IGNORECASE)
# Match currency in the same indexed text Qwen receives. No label from a
# bare order number can pass, even if the numeric value is a valid budget.
NUMBER_LABEL = r"[0-9][0-9,.]* \[(N[1-9][0-9]*)\]"
MONEY = r"\bZAR[ \t]+" + NUMBER_LABEL
MONEY_LABELS = re.compile(MONEY, re.IGNORECASE)
BUDGET_LABELS = re.compile(
    r"\b(?:budget(?: is| of)?|spending limit(?: is| of)?|can spend at most|"
    r"can spend up to|without (?:going over|exceeding)|a cap of)\s*:?\s+" + MONEY,
    re.IGNORECASE,
)
SPENDING_LIMIT = re.compile(r"spending limit[ \t]*:[ \t]+(?=ZAR[ \t])", re.IGNORECASE)
REFERENCE_LABELS = re.compile(r"\b(?:ref(?:erence)?|ticket|request)(?: number)?[ \t]*[:#]?[ \t]+"
                              + NUMBER_LABEL, re.IGNORECASE)
PRICE_LABELS = re.compile(MONEY + r"[ \t]+per pump\b", re.IGNORECASE)


@dataclass(frozen=True)
class PricePassage:
    id: str
    sku: str
    current: bool
    text: str


class PriceIndex:
    def __init__(self, passages):
        self.current_by_sku = {}
        seen = set()
        for passage in passages:
            if (type(passage.id) is not str or not passage.id.strip() or passage.id in seen
                    or type(passage.sku) is not str or not SKU.fullmatch(passage.sku)
                    or type(passage.current) is not bool
                    or type(passage.text) is not str or not passage.text.strip()):
                raise ValueError(f"Invalid or duplicate price passage: {passage!r}")
            seen.add(passage.id)
            if passage.current:
                self.current_by_sku.setdefault(passage.sku.upper(), []).append(passage)

    @classmethod
    def load(cls, path):
        with path.open(encoding="utf-8") as handle:
            return cls(PricePassage(**json.loads(line)) for line in handle if line.strip())

    def retrieve(self, question):
        codes = {match[0].upper() for match in SKU.finditer(question)}
        if len(codes) != 1:
            return None, "specify_one_pump_code"
        candidates = self.current_by_sku.get(next(iter(codes)), [])
        if not candidates:
            return None, "no_current_price_sheet"
        if len(candidates) > 1:
            return None, "multiple_current_price_sheets"
        return candidates[0], None


@dataclass(frozen=True)
class QuoteRequest:
    customer: MarkedQuestion
    context: MarkedQuestion | None = None
    passage: PricePassage | None = None
    budget_label: str | None = None
    price_label: str | None = None
    missing: str | None = None


def prepare(question, index):
    customer = mark_question(question)
    doc, problem = index.retrieve(question)
    if problem is not None:
        return QuoteRequest(customer, missing=problem)
    money = MONEY_LABELS.findall(customer.text)
    budget_matches = list(BUDGET_LABELS.finditer(customer.text))
    if len(money) != 1 or [match[1] for match in budget_matches] != money:
        return QuoteRequest(customer, passage=doc, missing="specify_one_explicit_zar_budget")
    if set(customer.values) - set(money) - set(REFERENCE_LABELS.findall(customer.text)):
        return QuoteRequest(customer, passage=doc, missing="unverified_number_roles")
    context = mark_question(question + "\n\nCurrent price sheet:\n" + doc.text)
    prices = [label for label in PRICE_LABELS.findall(context.text) if label not in customer.values]
    source_amounts = [label for label in MONEY_LABELS.findall(context.text) if label not in customer.values]
    if len(prices) != 1 or prices != source_amounts:
        return QuoteRequest(customer, passage=doc, missing="need_one_verified_unit_price")
    # Rewrite only the verified budget phrase in the source-backed model prompt.
    # Keep the labelled numbers, the original question and the cited passage intact.
    alias = SPENDING_LIMIT.match(customer.text, budget_matches[0].start())
    if alias:
        start, end = alias.span()
        context = MarkedQuestion(context.text[:start] + "My budget is " + context.text[end:], context.values)
    return QuoteRequest(customer, context, doc, money[0], prices[0])


def guarded_quote(request, outcome=None):
    """Check role and source before any planner result can become a quote."""
    missing = request.missing
    if missing is None:
        assert outcome is not None and request.context is not None and request.passage is not None
        expected = {"op": "max_affordable", "a": request.budget_label, "b": request.price_label}
        if outcome.status == "computed" and outcome.selection == expected:
            result = json.loads(outcome.answer)
            return {"status": "quoted", **result, "sources": [request.passage.id]}
        missing = "planner_did_not_verify_budget_and_price"
    return {"status": "needs_clarification", "answer": None, "unit": "", "sources": [], "reason": missing}


def apply_plan(request, raw):
    outcome = execute_selection(raw, request.context) if request.context is not None else None
    return guarded_quote(request, outcome)
