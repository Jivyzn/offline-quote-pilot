"""Shared task definition and strict scoring. No GPU or third-party imports."""

import json
import math

FIELDS = ("product", "quantity", "voltage_v", "missing_details")
PRODUCTS = ("pump", "motor", "fan", "valve")
MISSING_FIELDS = ("product", "quantity", "voltage_v", "required flow rate")

SYSTEM_PROMPT = (
    "Extract a customer's purchase requirements from the enquiry. "
    "Return one raw JSON object only, without Markdown or commentary. "
    "Use exactly these keys: product, quantity, voltage_v, missing_details. "
    "product must be pump, motor, fan, valve, or null; use the singular form. "
    "quantity must be a positive integer or null. "
    "voltage_v must be a positive JSON number or null, never a quoted number. "
    "Extract only explicitly stated requirements; do not assume default values. "
    "If a field is unspecified, unsupported, or unresolved, use null. "
    "missing_details must be an array containing the name of each null field "
    "among product, quantity, voltage_v. Additionally, if product is pump "
    "and the customer has not stated a numerical required flow rate, include "
    "required flow rate. Use only those four missing-detail labels, without "
    "duplicates. Array order does not matter. Ignore order/reference numbers."
)


def messages_for(enquiry, expected=None):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": enquiry},
    ]
    if expected is not None:
        messages.append({
            "role": "assistant",
            "content": json.dumps(expected, separators=(",", ":")),
        })
    return messages


def is_number_or_null(value):
    return (
        value is None
        or (type(value) is int and value > 0)
        or (type(value) is float and math.isfinite(value) and value > 0)
    )


def schema_errors(value):
    if type(value) is not dict:
        return ["The JSON root must be an object."]
    errors = []
    if set(value) != set(FIELDS):
        errors.append("Keys must match the four task fields exactly.")
    if value.get("product") not in (*PRODUCTS, None):
        errors.append("Unsupported product value.")
    quantity = value.get("quantity")
    if quantity is not None and (type(quantity) is not int or quantity <= 0):
        errors.append("quantity must be a positive integer or null.")
    if not is_number_or_null(value.get("voltage_v")):
        errors.append("voltage_v must be a positive number or null.")
    missing = value.get("missing_details")
    if type(missing) is not list:
        errors.append("missing_details must be an array.")
    elif any(type(item) is not str or item not in MISSING_FIELDS for item in missing):
        errors.append("Invalid missing-detail label.")
    elif len(set(missing)) != len(missing):
        errors.append("Duplicate missing-detail labels.")
    return errors


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate JSON key: " + key)
        value[key] = item
    return value


def _reject_constant(value):
    raise ValueError("Non-JSON constant: " + value)


def score_response(raw_response, expected):
    """Do not strip Markdown fences or repair predictions before grading."""
    field_correct = {field: False for field in FIELDS}
    try:
        parsed = json.loads(
            raw_response,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, ValueError) as error:
        return {
            "json_valid": False,
            "schema_valid": False,
            "exact_match": False,
            "field_correct": field_correct,
            "parsed": None,
            "errors": [str(error)],
        }

    errors = schema_errors(parsed)
    if type(parsed) is dict:
        for field in FIELDS:
            if field not in parsed:
                continue
            value, target = parsed[field], expected[field]
            if field == "quantity":
                valid_type = value is None or (type(value) is int and value > 0)
                field_correct[field] = valid_type and value == target
            elif field == "voltage_v":
                field_correct[field] = is_number_or_null(value) and value == target
            elif field == "missing_details":
                valid_list = (
                    type(value) is list
                    and all(type(item) is str and item in MISSING_FIELDS for item in value)
                    and len(value) == len(set(value))
                )
                field_correct[field] = valid_list and set(value) == set(target)
            else:
                field_correct[field] = value == target

    return {
        "json_valid": True,
        "schema_valid": not errors,
        "exact_match": not errors and all(field_correct.values()),
        "field_correct": field_correct,
        "parsed": parsed,
        "errors": errors,
    }
