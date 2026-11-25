# Experiment log

[Back to the project overview](../README.md) · [Benchmark methodology](BENCHMARKS.md) · [Model and training specification](MODEL.md) · [Retrieval pipeline](RETRIEVAL.md)

The project began as a JSON extraction exercise and became a prototype with separate components for retrieval, input selection, and exact calculation. The changes below show which problem each experiment addressed.

| Stage | What changed | Observed outcome |
|---|---|---|
| Setup and retrieval demo | Tested CUDA under WSL2 and retrieved a few documents by embedding similarity. | Qwen cited the supplied product and delivery facts. |
| Labs 02–03 · Extraction | Required strict JSON, fixed tokenization, and trained a small LoRA adapter. | After 100 updates: **500/500** valid JSON, **383/500** exact answers. Missing flow-rate flags remained an issue. |
| Lab 04 · Mixed training | Added contrastive extraction, arithmetic, decisions, and missing-evidence examples. | **459/500** extraction. On 100 arithmetic cases, the mixed adapter went from **65/100** direct to **82/100** with thinking enabled. |
| Labs 05–06 · Indexed planning | Moved arithmetic into Python. Replaced model-copied values with labels such as `[N2]`. | Raw numeric plans scored **45/100** on the original calculation questions. The dedicated indexed planner scored **191/224** across originals, rewordings, and abstentions. |
| Lab 07 · Order variation | Reordered budget, price, and irrelevant references in training. | **219/224** overall; reworded questions improved from **67/100** to **95/100**. |
| Lab 09 · Continued LoRA | Started from Lab 07 and added examples with budget references, document-supplied prices, and unavailable prices. | **7,074** updates and **28,296** example exposures across **7,800** synthetic cases. Validation and held-out arithmetic both reached **224/224**. |
| Lab 08 · Quote checks | Retrieved the current sheet by exact SKU and checked that the chosen inputs came from the right places. | Initially **426/432** correct cited quotes. Normalizing one budget phrase recovered six BP-109 abstentions without retraining. All **48/48** expected clarifications still passed. |
| Lab 10 · Offline export | Bundled local weights, adapter, tokenizer, catalog, code, and reports. | Reproduced **224/224** arithmetic and **480/480** quote regression cases, then scored **59/60** on fresh quotes. |

## Why label the numbers?

In one early plan, the model picked **8,000,002**, an order reference, as the budget. Exact division produced a wrong quote because the input was wrong. The correct computation was `floor(1,980 / 106) = 18` whole pumps. Labelling each number made the selection traceable, and balancing positions made it harder to learn a shortcut based on which number appeared first. The final quote check also rejects a plan whose operands do not match the verified evidence.

The first retrieval demo searched by text similarity. The final quote prototype looks up an exact SKU, then verifies that there is one eligible current price sheet.

## Train the final planner

Prepare the synthetic data and make Qwen3-0.6B available in the local Hugging Face cache. Activate a CUDA-enabled Python environment, then run from the repository root:

```bash
bash scripts/prepare_benchmarks.sh
HF_HUB_OFFLINE=1 python lab07/train_balanced_planner.py --output-dir lab07/outputs/role-balanced
HF_HUB_OFFLINE=1 python lab09/train_long.py --minutes 120 \
  --start-adapter lab07/outputs/role-balanced/adapter \
  --output-dir lab09/outputs/lab09
```

Lab 09 continues from the Lab 07 adapter. A two-hour run can complete a different number of updates on another GPU. Keep the result in a separate directory and measure it against the unchanged cases.
