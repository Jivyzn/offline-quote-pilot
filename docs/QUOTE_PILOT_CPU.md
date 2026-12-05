# Offline pump quote pilot

This Python 3.10+ demo calculates the maximum whole quantity a ZAR budget can buy at a retrieved unit price. It uses only Python's standard library and an included fictional price catalog.

```bash
python3 scripts/quote_pilot.py quote --sku BP-106 --budget-zar 3071.00
python3 scripts/quote_pilot.py review --message "Our budget is ZAR 3071.00 for BP-106. Can these pumps arrive by Friday?"
python3 -m unittest discover -s lab08/tests -v
```

The first command returns **12 pumps** before additional charges and cites `BP-106-CURRENT`, whose price is ZAR 249.00 per pump. The second returns `needs_clarification`. `review` may produce a `draft` for an explicit affordability request when it can verify the evidence. A free-form message never issues a quote through the review command. Use `quote` with explicitly supplied SKU and budget fields for an affordability result. The program prints results locally; it does not send anything or place an order.

The pipeline finds one current price passage by SKU, checks the budget and per-pump price, and computes the floor of their ratio with exact arithmetic. Historical passages are excluded. Missing or conflicting prices lead to clarification. Delivery, subtotal and mixed requests are outside this demo's scope. The text review rules are conservative heuristics rather than a general natural-language classifier.

Use `python3 scripts/quote_pilot.py --catalog PATH quote --sku BP-106 --budget-zar 3071.00` with a trusted local catalog. Each JSONL line has `id`, `sku`, `current` (a JSON boolean) and `text`. The supported active passage has an unambiguous amount in the form `ZAR 249.00 per pump`. The included catalog uses fictional prices.

## Why separate quoting from the model

The Qwen2.5-3B QLoRA refinement improved exact plans from 118/144 to 139/144 on the validation suite and from 101/144 to 118/144 on new wording. On the separate quote acceptance suite, both adapters returned 144/144 genuine quotes but each also returned 12 unsolicited quotes on requests with enough evidence to calculate the wrong action.

| Saved run replay | Saved planner route | Intent check + exact calculator |
|---|---:|---:|
| Acceptance: correct quotes | 144/144 | 144/144 |
| Acceptance: unsolicited quotes | 12 | 0 |
| Harder set: correct quotes, v2 adapter | 92/96 | 96/96 |
| Harder set: correct quotes, refined adapter | 91/96 | 96/96 |

These results are on the fictional suites. They support using an explicit affordability operation for the quote path; the optional free-text review remains a draft workflow. The adapters and original test runs stay with the broader planning research and are not needed to run this demo.
