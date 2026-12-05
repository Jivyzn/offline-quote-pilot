"""Verified synthetic planner examples for the timed Qwen2.5-3B run."""

from decimal import Decimal
from hashlib import sha256
import random

from refine_qwen25_quote_qlora import fingerprint, role_examples, verified_target
from indexed_plan import SYSTEM_PROMPT, mark_question
from train_qwen25_quote_qlora import build_data, choose_labels, compact_plan, zar


ROLES = {
    "max_affordable": ("max_affordable", "budget", "price"),
    "total_cost": ("total_cost", "qty", "price"),
    "total_flow": ("total_flow", "qty", "rate"),
    "min_pumps": ("min_pumps", "need", "rate"),
    "flow_per_hour": ("flow_per_hour", "rate", None),
    "remaining_items": ("remaining_items", "qty", "got"),
    "abstain": (None, None, None),
}
TRAIN = {
    "max_affordable": (
        "For {sku}, give the largest whole order we can place before extras. Work order {ref}. "
        "Archive reference {same_budget}. The purchasing ceiling is ZAR {budget}.",
        "Our approved spend is ZAR {budget}. Ticket {ref} concerns {sku}. "
        "Can we buy any at today's unit rate? Reply with the maximum count before fees.",
        "Reference {ref}. Could you fit the biggest integer quantity of {sku} into a cap of ZAR {budget}, excluding freight?",
        "Find the affordable number of whole {sku} pumps, before other charges. "
        "Request {ref}; old ticket {ticket}. Up to ZAR {budget} is available for the items.",
    ),
    "total_cost": (
        "For {sku}, give the amount owed for the order before extras. Work order {ref}. "
        "Archive reference {same_qty}. Purchasing committed to {qty} pumps.",
        "We committed to {qty} pumps on ticket {ref} for {sku}. Give the line amount in ZAR before fees.",
        "Reference {ref}. We need a subtotal for {qty} units of {sku}. Use the listed per-unit rate; exclude freight.",
        "Give the pre-charge total for this {sku} order. Request {ref}; old ticket {ticket}. "
        "Stock control has confirmed {qty} pumps for the order.",
    ),
    "total_flow": (
        "At {rate} L/min from each running pump, what flow do {qty} pumps deliver together? "
        "Their outputs add. Ignore the target flow of {need} L/min for this question.",
        "Log {ref} shows {qty} identical active lines. Each provides {rate} L/min and the flows add. Give their combined rate.",
        "All {qty} pumps discharge into a common header and the flow readings add. "
        "Each contributes {rate} L/min. Ticket {ticket} is just a reference. How much flow goes into the header?",
        "Compute the aggregate flow in L/min, using {rate} L/min per pump and {qty} active pumps with additive flows. "
        "An unused test line delivered {old_rate} L/min.",
    ),
    "min_pumps": (
        "At {rate} L/min from each pump, how many whole pumps meet or exceed {need} L/min? The stock count {qty} is unrelated.",
        "Reach a demand of {need} L/min with the fewest identical pumps. Test {ref} measured {rate} L/min per pump.",
        "The actual demand is {need} L/min. Old meter setting: {old_rate} L/min. "
        "Each candidate pump supplies {rate} L/min. What is the minimum whole count?",
        "Ticket {ticket}: each unit supplies {rate} L/min. We cannot go below {need} L/min. How many units are needed at minimum?",
    ),
    "flow_per_hour": (
        "The combined meter on test {ref} reads {rate} L/min. Convert this reading to litres per hour. Ignore the pump count of {qty}.",
        "The retired line used to run at {old_rate} L/min. Our current flow is {rate} L/min. Express the current rate in L/hour.",
        "Enter the litres per hour equivalent of {rate} litres each minute. The worksheet identifier is {ref}.",
        "For ticket {ticket}, the observed outflow is {rate} L/min. The target is {need} L/min, "
        "but convert only the observed outflow to an hourly rate.",
    ),
    "remaining_items": (
        "At the loading bay we signed for {got} units. Ref {ref}; our original order is for {qty} pumps. "
        "How many are still due?",
        "Request {ref} covers {qty} pumps. The courier has completed delivery of {got} units. Give the open balance in units.",
        "Purchase order: {qty} pumps. Ticket {same_qty} is just an ID. Received and counted: {got}. What quantity is unfulfilled?",
        "The delivery note records {got} received. The warehouse still has {stock} in general stock. "
        "Our order was for {qty}; how many from this order are missing?",
    ),
    "abstain": (
        "Our weekly limit is ZAR {budget_without_price} for {sku}, but the per-pump price is missing. "
        "Ticket {ref}. What's the most we can buy?",
        "Ticket {ref}: we have ZAR {budget} allocated for {sku}. The listed price is ZAR {price} per pump. "
        "We only need the dispatch date; no date was supplied.",
        "We have received {got} pumps against order {ref}. The original quantity isn't on the ticket. How many still have to arrive?",
        "For {qty} pumps at ZAR {price} each, what is the final delivered total including fees? The fee schedule was not provided.",
    ),
}
VALIDATION = {
    "max_affordable": (
        "Without going over ZAR {budget}, what is the highest purchasable quantity of {sku} in whole pieces before extras? Ref {ref}.",
        "Quantity only, please: the biggest whole {sku} purchase under the authorized cap before fees. "
        "Trace number {ticket}. The authorized cap is ZAR {budget}.",
    ),
    "total_cost": (
        "What amount appears on the merchandise line for {qty} units of {sku}? Ticket {ref}. Leave off additional fees.",
        "Price the order line for {sku}, excluding transport. Trace number {ticket}. We reserved {qty} pumps.",
    ),
    "total_flow": (
        "How much goes through the combined outlet each minute if all {qty} lines operate with {rate} L/min each and the flows add?",
        "We measured {rate} litres a minute from every pump in a {qty}-pump parallel bank whose flows add. Report the bank's total flow.",
    ),
    "min_pumps": (
        "Capacity per pump is {rate} L/min. The system spec calls for at least {need} L/min. What is the smallest installation count?",
        "We need to hit {need} L/min. The available pump produces {rate} L/min. "
        "What is the least whole number of pumps to put in service? Reference {ticket}.",
    ),
    "flow_per_hour": (
        "Restate observed outflow in litres per hour for this report. Ref {ref}; the meter displayed {rate} L/min.",
        "Our old process ran at {old_rate} L/min. The meter now reads {rate} litres per minute. Translate the new reading to litres per hour.",
    ),
    "remaining_items": (
        "The receiving sheet shows {got} already unpacked. Purchase authorization covered {qty}. How many of those units remain undelivered?",
        "Trace {ticket} belongs to an order of {qty} units. Delivered so far: {got}. What is left for the supplier to send?",
    ),
    "abstain": (
        "We ordered {qty} units. The carrier hasn't released the shipment timestamp. What day does ticket {ref} leave?",
        "Can we quote the lowest pump count to cover {need} L/min on ref {ref}? We haven't chosen a pump or obtained its individual flow rate.",
    ),
}
TEST = {
    "max_affordable": (
        "With our spend fixed, tell me how far the money stretches in whole {sku} pumps. "
        "Docket {ref}. Merchandise allowance ZAR {budget}; exclude delivery costs.",
        "For {sku} can I place a whole-unit order, and if so what is my maximum? "
        "The tracking code {same_budget} is unrelated. I won't spend over ZAR {budget} before add-ons.",
    ),
    "total_cost": (
        "Work out the goods-only charge for {sku}. Docket {ref}. We are taking {qty} pumps at the listed item rate.",
        "What do I owe for the pumps themselves on an order of {qty} {sku} units? "
        "Our filing code is {same_qty}. Please leave the extras out.",
    ),
    "total_flow": (
        "If all {qty} identical pumps feeding the outlet contribute {rate} L/min each and those contributions add, what flow comes out?",
        "I need the aggregate from a bank of {qty} in parallel, ignoring a separate {old_rate} L/min test. "
        "Our pumps each give {rate} litres a minute and flows are additive.",
    ),
    "min_pumps": (
        "What pump count lets this line reach {need} L/min without going under? Docket {ref}. A single machine moves {rate} L/min.",
        "At {rate} litres a minute per pump, give the least count that covers {need} litres a minute. "
        "The number {same_need} is only an old request ID here.",
    ),
    "flow_per_hour": (
        "Outflow is {rate} litres each minute. I need its hourly equivalent for the records; docket {ref}.",
        "At the counter we wrote down {rate} L/min for the current run. The figure {need} L/min is a target. How many litres per hour is the measured rate?",
    ),
    "remaining_items": (
        "Docket {ref} calls for {qty} pumps, of which {got} are here. Report the outstanding part of this shipment in whole units.",
        "We accepted {got} units on arrival. Back at purchase time we committed to {qty}. What number should I chase with dispatch?",
    ),
    "abstain": (
        "I have ZAR {budget_without_price} and would like to know the most I can order before charges, "
        "but I haven't got a unit price. Docket {ticket}.",
        "Docket {ref} has {qty} pumps on it. Please confirm if the order can arrive this week. We have no dispatch or delivery information.",
    ),
}

RECIPES = {
    "new_train": (TRAIN, 360, 57021, 700, "Current supplier rate for {sku}: ZAR {price} per pump before charges."),
    "validation": (VALIDATION, 16, 57022, 830, "The current {sku} price sheet gives ZAR {price} per pump before extras."),
    "test": (TEST, 16, 57023, 910, "For {sku}, the published merchandise price is ZAR {price} per pump."),
}


def generate(split):
    templates, repeats, seed, sku_start, sheet = RECIPES[split]
    rng = random.Random(seed)
    for j in range(repeats):
        for i in range(len(templates["max_affordable"])):
            # A cost/maximum-quantity pair shares a price and distractors, but
            # the intent and the type of the first operand differ.
            qty, need, rate = rng.randrange(2, 2401), rng.randrange(65, 12201), rng.randrange(7, 311)
            got, price = rng.randrange(qty + 1), rng.randrange(3701, 180001)
            exact = rng.randrange(2, 124) * price
            budget = (exact, exact - 1, exact + 1, 0, price - 1, qty * 100)[(j + i) % 6]
            values = {"sku": f"BP-{sku_start + j % 40}", "qty": f"{qty:,}", "same_qty": f"{qty:,}",
                      "need": need, "same_need": need, "rate": rate, "old_rate": rate + rng.randrange(1, 80),
                      "got": f"{got:,}", "stock": qty + rng.randrange(1, 500), "budget": zar(budget),
                      "same_budget": zar(budget), "budget_without_price": zar(budget or qty * 100), "price": zar(price),
                      "ref": rng.randrange(11_000_000, 21_000_000), "ticket": rng.randrange(31_000_000, 41_000_000)}
            expected = {"max_affordable": (budget // price, "pumps"),
                        "total_cost": (Decimal(qty * price) / 100, "ZAR"),
                        "total_flow": (qty * rate, "L/min"), "min_pumps": ((need + rate - 1) // rate, "pumps"),
                        "flow_per_hour": (rate * 60, "L/hour"), "remaining_items": (qty - got, "items"),
                        "abstain": None}
            for kind, (op, a, b) in ROLES.items():
                pattern = templates[kind][i]
                if kind in ("total_cost", "max_affordable"):
                    pattern += "\n\nCurrent price sheet:\n" + sheet
                selection = choose_labels(pattern, op, a, b)
                context = mark_question(pattern.format(**values))
                target = compact_plan(selection)
                verified_target(context, target, expected[kind])
                yield (f"long-{split}-{kind}-{j:03d}-{i}", kind, context, target)


def build_long_data():
    legacy, _ = build_data()
    replay = legacy["train"] + list(role_examples(training=True))
    splits = {name: list(generate(name)) for name in RECIPES}
    splits["train"] = splits["new_train"] + replay
    prior_unseen = list(role_examples(training=False))
    expected_disjoint = [splits["train"], splits["validation"], splits["test"], legacy["validation"], prior_unseen]
    used_prompts, used_ids = set(), set()
    for rows in expected_disjoint:
        prompts, ids = {row[2].text for row in rows}, {row[0] for row in rows}
        if len(prompts) != len(rows) or len(ids) != len(rows) or prompts & used_prompts or ids & used_ids:
            raise ValueError("Duplicate prompts or IDs across planner data splits.")
        used_prompts.update(prompts)
        used_ids.update(ids)
    manifest = {key: fingerprint(rows) for key, rows in splits.items()}
    return splits, {**manifest, "replay": fingerprint(replay), "prior_unseen": fingerprint(prior_unseen),
                    "prompt_sha256": sha256(SYSTEM_PROMPT.encode()).hexdigest(), "synthetic_only": True}
