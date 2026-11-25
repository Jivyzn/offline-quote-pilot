# Experiment log

| Stage | Change | Observed outcome |
|---|---|---|
| Setup and retrieval demo | CUDA in Ubuntu 22.04 under WSL2; tiny embedding-based retrieval experiment | The model used retrieved product and delivery facts in a cited answer. |
| Labs 02–03 | Strict JSON extraction; repaired tokenization and trained a small LoRA | 500/500 valid JSON, 383/500 exact after 100 updates. Flow-rate flags remained the main error. |
| Lab 04 | Added contrastive extraction, calculation, decisions and missing facts | 459/500 extraction; mixed adapter went from 65/100 arithmetic direct to 82/100 with thinking. |
| Labs 05–06 | Moved arithmetic into Python and used labels instead of copying raw numbers | 45/100 with raw numeric plans; dedicated indexed planner reached 191/224. |
| Lab 07 | Balanced the order of operands and unrelated references | 219/224; reworded suite grew from 67/100 to 95/100. |
| Lab 09 | Continued training from Lab 07 with budget references and price evidence examples | 7,074 updates, 28,296 example exposures over 7,800 distinct synthetic cases; 224/224 validation and held-out test. |
| Lab 08 | Retrieved current sheets by exact SKU, checked operand provenance and quoted only verified plans | Initially 426/432 answerable quotes. A budget wording adjustment recovered six BP-109 abstentions; all 48 expected clarifications still passed. |
| Lab 10 | Copied base weights, adapter, tokenizer, code and reports into an offline bundle | Reproduced all 704 prior cases from the copied files, then passed 59/60 on the fresh quote set. |

## Why separate the components?

Qwen decides which operation and inputs the enquiry refers to. Retrieval supplies current facts. Python computes the result, such as floor(budget / price) for whole units. The guard checks that the selected budget comes from the request and the unit price comes from the retrieved sheet. The first semantic retrieval demo and the final exact-SKU lookup are distinct experiments.

## Train the final planner

Prepare the synthetic data as described in the README, and make the base model available locally in the CUDA environment. Then run:

```bash
HF_HUB_OFFLINE=1 python lab07/train_balanced_planner.py --output-dir lab07/outputs/role-balanced
HF_HUB_OFFLINE=1 python lab09/train_long.py --minutes 120 \
  --start-adapter lab07/outputs/role-balanced/adapter --output-dir lab09/outputs/lab09
```

A time-limited run can complete a different number of optimizer updates on another GPU. Preserve the original adapter and compare new runs on the unchanged suites.
