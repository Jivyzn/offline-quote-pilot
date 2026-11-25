# Business Quote Pilot

An offline quoting prototype built with **Qwen3-0.6B, LoRA, retrieval by SKU, and exact Python arithmetic**. Given a budget and a product code, it returns the maximum whole quantity before extra charges, with a citation to the current price sheet. Missing or conflicting evidence triggers a clarification.

```mermaid
flowchart LR
    Q[Customer enquiry] --> R[Retrieve current SKU price]
    R --> P[Qwen selects labelled inputs]
    P --> G[Verify budget and price]
    G --> C[Calculate and cite]
    R --> A[Ask for clarification]
    G --> A
```

## Iteration 1 results

| Suite | Result | What it checks |
|---|---:|---|
| Held-out arithmetic | **224/224** | Correct operation and inputs, including 24 abstentions |
| Quote regression | **480/480** | 432 cited quotes, 48 correct clarifications |
| Fresh quote benchmark | **59/60** | New amounts and wording, including exact, one-cent-short and zero-unit budgets |

**Zero wrong quotes were issued** on either quote suite. The fresh miss, `BP-109-one_cent_short`, was an unnecessary clarification and stays in the benchmark for iteration 2. In a separate diagnostic, the raw planner computed on **430/432** questions when the price sheet was withheld. The evidence check is part of the measured system.

The exported 1.44 GiB bundle passed a 35-file checksum check and a GPU smoke test with an empty Hugging Face cache. These are **synthetic benchmarks with a fictional catalog**. See the [experiment log](docs/EXPERIMENTS.md), [metrics](benchmarks/results.json), and [fixed comparison cases](benchmarks/fresh-quotes-v1/cases.json).

## Run the CPU reference checks

From the repository root, with Python 3.10+:

```bash
bash scripts/prepare_benchmarks.sh
python lab06/evaluate_planner.py --split test --check
python lab08/evaluate_quotes.py --check
```

The generators recreate the synthetic datasets locally. The CPU checks supply known selections to exercise retrieval, arithmetic and grading; they do not run the model.

## Run the GPU benchmark

Use a CUDA-enabled PyTorch environment with Transformers, PEFT, Accelerate, Hugging Face Hub, Tokenizers and Safetensors. The reported run used WSL2 Ubuntu 22.04, Python 3.10, PyTorch 2.10.0+cu128, Transformers 5.20.1, PEFT 0.21.2 and an RTX 3050 Laptop GPU. Cache the base model locally and supply your trained adapter. Training steps are in [the experiment log](docs/EXPERIMENTS.md).

```bash
adapter=lab09/outputs/lab09/adapter
HF_HUB_OFFLINE=1 python lab06/evaluate_planner.py --split test --adapter "$adapter"
HF_HUB_OFFLINE=1 python lab08/evaluate_quotes.py --adapter "$adapter"
HF_HUB_OFFLINE=1 python scripts/fresh_quotes.py --adapter "$adapter" --output runs/fresh-0.6b.json
```

Model weights and adapters are stored separately from the source. The [offline packaging guide](docs/OFFLINE.md) explains how to assemble a bundle from local weights and saved reports.

## What’s next

Run a stock ~2B model on the same 60 cases before training it. Hold retrieval, arithmetic and the guard fixed; report raw selection, correct quotes, clarifications, runtime and memory. Label the stock-2B versus tuned-0.6B comparison as a system comparison: it changes both the base model and tuning. A stock-0.6B control would help isolate the size effect.
