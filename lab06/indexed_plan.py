"""Select labels attached to enquiry numbers, then reuse the Lab 05 calculator."""

from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
LAB05 = ROOT.parent / "lab05"
sys.path.insert(0, str(LAB05))
from calculator import NUMERAL, OPERATIONS, Plan, _unique_object, run_plan

SYSTEM_PROMPT = """Select the calculator operation and the number labels from the customer question.
Each label like [N1] follows its number. Put labels in quotes without brackets, such as "N1".
Output one raw JSON object with exactly op, a, b. Do not output amounts or calculate a result.
Ignore order references and other numbers not needed for the requested operation.
Use these operations and roles:
- total_flow: a = pump count, b = L/min from each pump; flows must be additive.
- min_pumps: a = minimum required L/min, b = L/min from each pump, to find a whole count.
- flow_per_hour: a = the given L/min, b = null.
- total_cost: a = item count, b = ZAR per item, to find the total before extras.
- max_affordable: a = total budget in ZAR, b = ZAR per pump, to find a whole count.
- remaining_items: a = ordered item count, b = delivered item count.
If a required value is missing or no operation fits, return {"op":null,"a":null,"b":null}.
Use only labels from the current question.
Example: Each pump supplies 137 [N1] L/min. Need at least 1498 [N2] L/min. How many whole pumps?
{"op":"min_pumps","a":"N2","b":"N1"}
"""


@dataclass(frozen=True)
class MarkedQuestion:
    text: str
    values: dict[str, Decimal]


def mark_question(question):
    # Reserve bracketed labels for this function; the input may already contain that notation.
    question = re.sub(r"\[(N[0-9]+)\]", r"(\1)", question, flags=re.IGNORECASE)
    question = question.replace("−", "-")
    values = {}

    def mark(match):
        label = f"N{len(values) + 1}"
        numeral = match[0]
        values[label] = Decimal(numeral.replace(",", ""))
        return f"{numeral} [{label}]"

    return MarkedQuestion(NUMERAL.sub(mark, question), values)


def messages_for(marked):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": marked.text}]


@dataclass(frozen=True)
class Outcome:
    status: str
    selection: dict | None = None
    plan: Plan | None = None
    answer: str | None = None
    error: str | None = None


def _reject_constant(value):
    raise ValueError("Non-JSON constant: " + value)


def execute_selection(raw, marked):
    if not isinstance(raw, str) or len(raw) > 4096:
        return Outcome("invalid_selection", error="Expected one short JSON object.")
    try:
        selection = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        return Outcome("invalid_selection", error=str(exc))
    if type(selection) is not dict or set(selection) != {"op", "a", "b"}:
        return Outcome("invalid_selection", error="Expected exactly op, a, and b.")
    op, a, b = selection["op"], selection["a"], selection["b"]
    if op is None and a is None and b is None:
        return Outcome("abstained", selection=selection)
    if type(op) is not str or op not in OPERATIONS:
        return Outcome("invalid_selection", selection=selection, error="Unsupported operation.")
    if type(a) is not str or (op == "flow_per_hour" and b is not None) or (
        op != "flow_per_hour" and (type(b) is not str or a == b)
    ):
        return Outcome("invalid_selection", selection=selection,
                       error="Select two distinct labels, or one label and null for flow_per_hour.")
    if a not in marked.values or (b is not None and b not in marked.values):
        return Outcome("unknown_label", selection=selection, error="Label not attached to this question.")
    plan = Plan(op, marked.values[a], None if b is None else marked.values[b])
    checked, status, answer, error = run_plan(plan.to_json())
    return Outcome(status, selection=selection, plan=checked, answer=answer, error=error)
