# Retrieval, planning, and quote validation

[Project overview](../README.md) · [Model and fine-tuning](MODEL.md) · [Benchmark methodology](BENCHMARKS.md)

Two retrieval approaches were explored. The first was a small semantic retrieval demo: text embeddings and cosine similarity ranked a few passages. Supplying the retrieved passages let Qwen cite the P12 duty-cycle note and the Durban delivery information. The final quote pilot uses **exact SKU lookup** for a different reason: a similar product is not a reliable source for a price. There is no embedding model, vector database, similarity threshold, or network call in the released quote path.

## The local price catalog

Each line of [`lab08/price_passages.jsonl`](../lab08/price_passages.jsonl) has an `id`, a `sku`, a Boolean `current` flag, and passage `text`. The 20 fictional records cover 15 SKUs: 12 priced products with current sheets, five archived records (including an archive-only SKU), two conflicting current records for BP-802, and one current record without a price for BP-803. “Current” is a flag in the file; the prototype does not infer it from a date.

For example, `BP-109-CURRENT` carries **ZAR 426.40 per pump**. The catalog is passed in at inference. The Lab 09 training generator used independently generated price examples to teach the role of a supplied price sheet; it did not read these catalog records.

## One request through the pipeline

1. **Find a current source.** [`PriceIndex`](../lab08/quote_rag.py) normalizes a `BP-###` code and looks it up in a dictionary containing only current records. A missing or ambiguous SKU, no current sheet, or multiple current sheets returns a reason for clarification.
2. **Verify inputs before generation.** The question must contain one explicit budget in ZAR and no unaccounted-for numeric roles. Ticket/reference numbers can be present. The selected sheet must contain one verifiable `ZAR … per pump` value. The code tags eligible numbers left to right and appends the retrieved passage for Qwen.
3. **Have the model select labels.** Qwen returns one strict JSON object. With a budget of ZAR 20,893.60 tagged `N1`, ticket 4227 tagged `N2`, and source price ZAR 426.40 tagged `N3`, the expected plan is `{"op":"max_affordable","a":"N1","b":"N3"}`. The ticket number never becomes an operand of an issued quote.
4. **Validate and calculate.** [`indexed_plan.py`](../lab06/indexed_plan.py) checks JSON keys and resolves labels to decimal values. [`calculator.py`](../lab05/calculator.py) validates numeric bounds, operation-specific rules, and whole-cent currency. It uses `Decimal` for exact amounts and `Fraction` where exact floor or ceiling division matters.
5. **Decide whether to issue the quote.** The quote guard requires the plan's operation and operand labels to match the verified budget and price. If they do, the result is **49 pumps before extras**, with `BP-109-CURRENT` as the citation. Wrong labels, invalid plans, and model abstention lead to clarification. The price-sheet ID comes from retrieval, not from generated text.

The calculator also supports total flow, minimum pumps, flow conversion to litres per hour, total cost, and remaining items. The quote path exposes just **maximum affordable whole units**. A valid zero-unit answer is distinct from an unknown price. Taxes, delivery charges, discounts, inventory, and live customer requests are outside this prototype's scope.

## Why the independent checks matter

On the original quote suite, the planner was also called with the source removed. It generated **430 executable plans and two unknown-label plans** on the 432 normally answerable cases. The raw plans were never issued as quotes. This measures what the model did with incomplete evidence, separate from what the guarded application allowed.

One first-run failure was a false abstention on six BP-109 cases combining the same price-sheet wording with `Spending limit: ZAR …`. We tested the budget wording and sheet wording separately; either change recovered all six in the focused probe. The released fix only rewrites that already-verified budget phrase in the model input to `My budget is ZAR …`. The numbers, labels, sheet, selector check and weights stayed the same. The full regression then passed **480/480**. The later **59/60** fresh result shows that false abstention can still happen.

For benchmark commands and which paths are tested, see [Benchmark methodology](BENCHMARKS.md). To run without the Hub cache, use the [offline export guide](OFFLINE.md).
