# Benchmark methodology

[Back to the project overview](../README.md) · [Recorded metrics](../benchmarks/results.json) · [Training run metrics](../benchmarks/training-runs.json)

The published baseline is **Qwen3-0.6B with the Lab 09 LoRA**, run locally in FP16. The first two suites were reproduced from the offline bundle. The fresh suite uses new wording and amounts against the same fictional price catalog.

| Suite | What the score counts | Recorded result |
|---|---|---:|
| Held-out arithmetic | Correct computed result or correct abstention; exact selection also recorded | **224 / 224**, all selections matched |
| Quote regression | Correct count and citation for answerable requests; correct clarification for the rest | **432 / 432** quotes, **48 / 48** clarifications |
| Fresh quotes v1 | The same quote checks on requests with new wording and amounts | **35 / 36** quotes, **24 / 24** clarifications |

The arithmetic suite has 100 original prompts and 100 rewordings of those scenarios, plus 24 abstention cases. The 200 calculation prompts are paired variants. The quote regression was rerun after a wording fix; it measures whether earlier cases still pass.

The [60 fresh cases](../benchmarks/fresh-quotes-v1/cases.json) include exact budgets, budgets one cent below a whole-unit boundary, budgets that buy zero units, and cases with missing or conflicting evidence. An answer of **zero units** is a valid numeric answer. A clarification on an answerable request counts as a miss. The one observed miss was `BP-109-one_cent_short`. No incorrect quotes were issued on either quote suite.

## What each component is responsible for

- **Retrieval:** Find exactly one current price sheet for the requested SKU, or identify why that cannot be done.
- **Planner:** Select an operation and numbered inputs from the enquiry and evidence. An answer can be numeric and still have the wrong inputs.
- **Calculator and quote check:** Compute with decimal arithmetic. Issue a quote only when the selected operands match the verified budget and source price. Otherwise return a clarification.

The 480-case suite also runs an evidence-withheld diagnostic on its 432 answerable requests. This is a raw planner test outside the quote-issuing path. Without the sheet, **430 plans executed and 2 referenced an unknown label**. Those executions were not emitted quotes. The fresh 60-case runner does not run that diagnostic.

## Reproduce and compare

Use the [README commands](../README.md#quick-start) to recreate the data and run the checks. CPU reference checks use known selections; GPU runs measure generated selections. The fresh runner saves per-case outputs in the JSON path supplied with `--output`.

For the next comparison, keep the catalog, case file and scoring code fixed. Report correct quotes, unnecessary clarifications, wrong quotes, raw selections, runtime and memory separately. A comparison of **stock ~2B vs. tuned 0.6B** changes both model size and tuning; a **stock 0.6B** control helps distinguish those effects. These synthetic test results do not measure accuracy on live customer requests.
