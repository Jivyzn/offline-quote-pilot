"""Execute six explicit business calculations using decimal and integer arithmetic."""

import argparse
from dataclasses import dataclass
from decimal import Decimal, DecimalException, localcontext
from fractions import Fraction
import json
import re

OPERATIONS = frozenset({
    "total_flow", "min_pumps", "flow_per_hour", "total_cost", "max_affordable", "remaining_items",
})
PLAN_PROMPT = """Convert the customer's arithmetic question into a calculator request.
Return exactly one raw JSON object with keys op, a, b. Do not calculate the answer.
Use unquoted numbers for inputs. Copy the original numbers; do not round or convert them.
Choose the operation and argument order below:
- total_flow: a = number of pumps, b = L/min per pump, when flows add.
- min_pumps: a = required L/min, b = L/min per pump, for the minimum whole count.
- flow_per_hour: a = given L/min, b = null, to convert to litres per hour.
- total_cost: a = number of items, b = ZAR per item, for the cost before extras.
- max_affordable: a = budget in ZAR, b = ZAR per item, for the maximum whole count.
- remaining_items: a = number ordered, b = number already delivered.
If this operation is unsupported or a necessary number is missing, return {"op":null,"a":null,"b":null}.
Example: "Need 1498 L/min. Each pump delivers 137 L/min. What minimum count is needed?"
{"op":"min_pumps","a":1498,"b":137}
Example: "Each pump costs ZAR 799. With ZAR 14019, how many whole pumps can I buy?"
{"op":"max_affordable","a":14019,"b":799}
"""


class PlanError(ValueError):
    pass


@dataclass(frozen=True)
class Plan:
    op: str | None
    a: Decimal | None
    b: Decimal | None

    def to_json(self):
        return (
            '{"op":' + json.dumps(self.op) + ',"a":' + json_number(self.a)
            + ',"b":' + json_number(self.b) + '}'
        )


def json_number(n):
    return "null" if n is None else format(n, "f") if type(n) is Decimal else str(n)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise PlanError("Duplicate key: " + key)
        result[key] = value
    return result


def _reject_constant(value):
    raise PlanError("Invalid JSON constant: " + value)


def _operand(value, name):
    if type(value) not in (int, Decimal):
        raise PlanError(f"{name} must be an unquoted JSON number; booleans are not numbers.")
    value = Decimal(value)
    if not value.is_finite() or value < 0 or value > 10**9 or value.as_tuple().exponent < -6:
        raise PlanError(f"{name} must be between 0 and 1 billion, with at most six decimal places.")
    return Decimal(0) if not value else value


def parse_plan(raw):
    if not isinstance(raw, str) or len(raw) > 4096:
        raise PlanError("The request must be one short JSON object.")
    try:
        data = json.loads(raw, parse_float=Decimal,
                          object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, DecimalException, RecursionError) as exc:
        raise PlanError("Invalid plan JSON: " + str(exc)) from exc
    if type(data) is not dict or set(data) != {"op", "a", "b"}:
        raise PlanError("The plan must have exactly op, a, and b.")
    op = data["op"]
    if op is None and data["a"] is None and data["b"] is None:
        return Plan(None, None, None)
    if type(op) is not str or op not in OPERATIONS:
        raise PlanError("Unsupported operation or incomplete abstention.")
    a = _operand(data["a"], "a")
    if op == "flow_per_hour":
        if data["b"] is not None:
            raise PlanError("For flow_per_hour, b must be null.")
        return Plan(op, a, None)
    b = _operand(data["b"], "b")
    if op in {"total_flow", "total_cost", "remaining_items"} and a != a.to_integral_value():
        raise PlanError("The item or pump count must be a whole number.")
    if op == "remaining_items" and (b != b.to_integral_value() or b > a):
        raise PlanError("Delivered count must be whole and cannot exceed the order count.")
    if op in {"min_pumps", "max_affordable"} and not b:
        raise PlanError("The per-pump rate or price must be greater than zero.")
    if op in {"total_cost", "max_affordable"}:
        amounts = (b,) if op == "total_cost" else (a, b)
        if any((Fraction(amount) * 100).denominator != 1 for amount in amounts):
            raise PlanError("ZAR amounts must be representable in whole cents.")
    return Plan(op, a, b)


NUMERAL = re.compile(r"(?<![\w.,+\-])(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?!\w|[.,][0-9])")


def operands_present(plan, enquiry):
    """A literal-value guard; it does not prove which role each number plays."""
    numbers = {Decimal(match[0].replace(",", "")) for match in NUMERAL.finditer(enquiry)}
    return all(n is None or n in numbers for n in (plan.a, plan.b))


def calculate(plan):
    """The caller supplies a validated plan; no expression text is executed."""
    op, a, b = plan.op, plan.a, plan.b
    if op is None:
        raise PlanError("No calculation was requested.")
    sa, sb = json_number(a), json_number(b)
    with localcontext() as context:
        context.prec = 36
        if op == "total_flow":
            result, unit, expression = a * b, "L/min", f"{sa} * {sb}"
        elif op == "min_pumps":
            result, unit, expression = -(-Fraction(a) // Fraction(b)), "pumps", f"ceil({sa}/{sb})"
        elif op == "flow_per_hour":
            result, unit, expression = a * 60, "L/hour", f"{sa} * 60"
        elif op == "total_cost":
            result, unit, expression = (a * b).quantize(Decimal("0.01")), "ZAR", f"{sa} * {sb}"
        elif op == "max_affordable":
            result, unit, expression = Fraction(a) // Fraction(b), "pumps", f"floor({sa}/{sb})"
        elif op == "remaining_items":
            result, unit, expression = int(a - b), "items", f"{sa} - {sb}"
        else:
            raise PlanError("Unsupported operation.")
    number = json_number(result)
    explanation = f"{expression} = {number} {unit}."
    return '{"answer":' + number + ',"unit":' + json.dumps(unit) + ',"explanation":' + json.dumps(explanation) + '}'


def run_plan(raw, enquiry=None):
    try:
        plan = parse_plan(raw)
    except PlanError as exc:
        return None, "invalid_plan", None, str(exc)
    if plan.op is None:
        return plan, "abstained", None, "Missing inputs or an unsupported request."
    if enquiry is not None and not operands_present(plan, enquiry):
        return plan, "ungrounded_operands", None, "Every operand must appear as a numeral in the question."
    return plan, "computed", calculate(plan), None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", help="The calculator request as a JSON object.")
    args = parser.parse_args()
    _, status, answer, error = run_plan(args.plan)
    if status != "computed":
        parser.exit(2, f"{status}: {error}\n")
    print(answer)
