"""A conservative intent check for the affordability-only quote route."""

import json
import re

from quote_rag import apply_plan, prepare


ABSTAIN = '{"op":null,"a":null,"b":null}'
SPAN = r"[^.!?;]{0,120}"
OTHER_ACTION = re.compile(
    r"\b(?:subtotals?|total\s+(?:(?:order|item|purchase)\s+)?(?:cost|price|charge)s?|"
    r"how\s+much\b[^.!?;]{0,90}\b(?:cost|pay|owe)|what\s+(?:would|will|does)\b[^.!?;]{0,90}\bcost|"
    r"when\b[^.!?;]{0,90}\b(?:ship(?:ped|ping)?|deliver(?:y|ed)?|arriv(?:e|al))|"
    r"(?:can|could|will|would)\b[^.!?;]{0,85}\b(?:ship|arrive|deliver)\s+(?:by|on|before|this|next)|"
    r"(?:delivery|shipment|shipping|arrival|dispatch)\s+(?:date|timing|time|schedule|window|status|update|information|info)|"
    r"eta|lead\s+time|in\s+stock|outstanding\s+(?:qty|quantity|units)|still\s+due|"
    r"minimum\s+(?:whole\s+)?(?:number|count|quantity))\b"
)
DECLINED = re.compile(
    r"\b(?:do\s+not|don't|never|no\s+need\s+to|not\s+asking\s+you\s+to)\s+"
    r"(?:quote\b|(?:send|give|return|calculate|work\s+out|tell|estimate|say)\b[^.!?;]{0,60}"
    r"\b(?:quote|how\s+many|quantity|count|afford|affordable)\b)|"
    r"\b(?:no\s+quote\s+(?:is\s+)?(?:needed|required)|only\s+checking\s+(?:delivery|timing))\b"
)
AFFORD = r"(?:afford(?:able)?|(?:can|could)\s+(?:i|we|procurement)\s+(?:buy|purchase|order|get|place)|fit\s+(?:a|the|our|this|within))\b"
REQUEST = r"(?:give|send|return|identify|calculate|work\s+out|find|tell|specify)"
AFFORDABILITY = (
    re.compile(rf"\b(?:how\s+many|what\s+(?:quantity|number|count))\b{SPAN}\b{AFFORD}"),
    re.compile(r"\b(?:can|could)\s+(?:i|we|procurement)\s+afford\b"),
    re.compile(rf"\b(?:what(?:'s|\s+is)|{REQUEST})\s+(?:(?:me|us)\s+)?(?:the\s+)?"
               rf"(?:most|maximum|largest|greatest|highest)\b{SPAN}\b(?:count|quantity|number|order|pumps?|units|{AFFORD})\b"),
    re.compile(rf"\b(?:{REQUEST}|need)\s+(?:(?:me|us)\s+)?(?:a|the)\s+"
               rf"(?:whole\s+count|whole\s+quantity|count\s+of\s+whole|whole\s+{SPAN}\bcount)\b"),
)


def intent_block(question):
    """Return a block reason, or None for an explicit affordability/count request."""
    text = " ".join(question.casefold().replace("\u2019", "'").replace("\u2018", "'").split())
    if DECLINED.search(text) or OTHER_ACTION.search(text):
        return "different_or_mixed_request"
    if not any(pattern.search(text) for pattern in AFFORDABILITY):
        return "affordability_request_not_clear"
    return None


def verified_affordability_plan(request):
    """Build the fixed operation only after the quote entry point has established intent."""
    if request.context is None:
        return None
    return json.dumps({"op": "max_affordable", "a": request.budget_label, "b": request.price_label})


def select_plan(question, request, planner=None):
    """Gate on raw customer text; only use verified labels for an allowed quote.

    A supplied planner is called only for an allowed request; with no planner,
    the fixed affordability operation is built from the verified evidence.
    """
    if request.context is None:
        return None, "evidence_check"
    reason = intent_block(question)
    if reason is not None:
        return ABSTAIN, reason
    if planner is not None:
        return planner(request.context), "allow"
    return verified_affordability_plan(request), "allow"


def intent_checked_quote(question, index, planner=None):
    """Experimental quote entry point; don't call the planner on blocked input."""
    request = prepare(question, index)
    raw, decision = select_plan(question, request, planner)
    return {**apply_plan(request, raw), "intent_check": decision}
