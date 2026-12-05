# Offline Quote Pilot

![Offline Quote Pilot banner: an example quote for 49 units, backed by the BP-109 price sheet](docs/assets/quote-pilot.svg)

An offline prototype that answers **“How many units can I buy for this budget?”** The CPU quote command looks up the current price by product code (SKU), divides the budget by the unit price, and rounds down. If the price is missing or conflicting, it asks for clarification. The repository also contains the Qwen3-0.6B and Qwen2.5-3B experiments that trained a model to select the operation and inputs for broader planning tasks.

[Quick start](#quick-start) · [0.6B results](#iteration-1-results) · [3B results and training](#iteration-2-qwen25-3b) · [Retrieval & validation](#retrieval-and-quote-checks) · [Offline export](docs/OFFLINE.md)

## Quick start

From the repository root, use Python 3.10 or later. The CPU demo uses Python's standard library and the included fictional catalog.

```bash
python3 scripts/quote_pilot.py quote --sku BP-106 --budget-zar 3071.00
python3 scripts/quote_pilot.py review --message "Our budget is ZAR 3071.00 for BP-106. Can these pumps arrive by Friday?"
python3 -m unittest discover -s lab08/tests -v
```

The first command returns **12 pumps before additional charges**, citing `BP-106-CURRENT`. The second asks for clarification. A free-text review can produce a draft, while the quote command takes an explicit SKU and budget. See [how the CPU quote pilot works](docs/QUOTE_PILOT_CPU.md).

## A quote through the original 0.6B planner

> **Customer:** How many BP-109 pumps can I buy before extra charges? Spending limit: ZAR 20,893.60. Ticket 4227.
>
> **Pilot:** 49 pumps before extra charges. Source: `BP-109-CURRENT`.

The current sheet lists **ZAR 426.40 per pump**. Qwen sees three numbered values:

| Label | Value | Where it came from |
|---|---:|---|
| `N1` | ZAR 20,893.60 | Customer's budget |
| `N2` | 4227 | Ticket reference |
| `N3` | ZAR 426.40 | Retrieved price sheet |

Qwen emits a plan in strict JSON. It selects labels and leaves the arithmetic to Python:

```json
{"op":"max_affordable","a":"N1","b":"N3"}
```

Python resolves those labels and computes **⌊20,893.60 ÷ 426.40⌋ = 49**. The final check requires the chosen labels to match the verified budget and price. The application attaches the ID of the retrieved sheet as the citation.

## Model and fine-tuning

| Setting | Recorded pilot |
|---|---|
| Base model | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B): 28 decoder layers, hidden size 1,024, 16 query heads and 8 key/value heads |
| What's trainable | Rank-8 LoRA on `q_proj` and `v_proj` in every layer; alpha 16, dropout 0.05. The base model stays frozen. |
| Parameter count | **1,146,880 trainable** out of **597,196,800** total with the adapter (**0.1920%**). That is 24,576 query parameters + 16,384 value parameters per layer, × 28 layers. |
| Precision | Unquantized BF16 base and FP32 adapter parameters during training; unquantized FP16 base for inference |
| Final training run | Lab 09 continued from the Lab 07 adapter with AdamW, a `3e-5` learning rate after a 10-update warmup, and 4 examples per update (microbatch 1 × accumulation 4) |
| Training cost | **7,074 updates in about 2 hours**; 28,296 example exposures (~3.63 passes). Peak PyTorch tensor allocation was **2,002 MiB** on the RTX 3050 Laptop GPU. |

Only the target JSON and end-of-sequence token contribute to training loss; the prompt and padding are masked. A missing-input example teaches the model to emit `{"op":null,"a":null,"b":null}`. The released planner uses greedy decoding with thinking disabled and at most 128 new tokens.

### What the model trained on

| Lab 09 synthetic data | Prompts |
|---|---:|
| Replayed Lab 07 cases: 1,500 original arithmetic prompts, 1,500 rewrites with reordered numbers, and 600 abstention prompts | 3,600 |
| New budget questions with the price stated directly | 2,400 |
| New questions with a supplied price-sheet passage | 1,200 |
| New questions with no available price | 600 |
| **Total distinct prompts** | **7,800** |

We varied where the budget, price, and reference appeared because exact arithmetic still gives a wrong answer when the model chooses the wrong number. The added examples include exact multiples, budgets one cent short, and budgets below the price of one unit. Their prices were generated independently of the catalog shipped with the pilot.

See the [full training spec](docs/MODEL.md), [experiment history](docs/EXPERIMENTS.md), and [recorded training metrics and dataset hashes](benchmarks/training-runs.json).

## Retrieval and quote checks

The original 0.6B pilot looks up an **exact product code** in a [local, fictional catalog](lab08/price_passages.jsonl): 20 records across 15 SKUs, including archived, conflicting, and missing-price entries. It verifies that there is one current sheet with a usable ZAR unit price and one explicit budget before calling the model. The earlier retrieval demo ranked passages using embeddings. The original planner and the CPU quote command both use the local SKU index.

```mermaid
flowchart LR
    Q["Customer enquiry"] --> E["Find and verify the current price"]
    E --> M["Qwen selects the operation and inputs"]
    M --> V["Calculate and check the selected inputs"]
    V -->|"Verified"| O["Quote with a source"]
    E -->|"Missing or conflicting evidence"| C["Ask for clarification"]
    V -->|"Invalid selection or abstention"| C
```

The first quote regression produced six unnecessary clarifications on BP-109. We kept the weights and evidence fixed and normalized the already-verified budget wording from `Spending limit: ZAR …` to `My budget is ZAR …` in the model prompt. The rerun recovered all six. See the [retrieval and validation walkthrough](docs/RETRIEVAL.md) for the full path.

## Iteration 1 results

| Evaluation | Result | What passed |
|---|---:|---|
| Held-out arithmetic | **224 / 224** | 200 numeric answers and 24 correct abstentions |
| Quote regression | **480 / 480** | 432 correct cited quotes and 48 expected clarifications |
| Fresh quote cases | **59 / 60** | 35 of 36 answerable quotes and all 24 expected clarifications |

**Zero wrong quotes were issued on either quote suite.** The sole fresh miss, `BP-109-one_cent_short`, was an unnecessary clarification. In a diagnostic with the price sheet withheld, the raw model still returned plans that executed on **430 of 432** answerable questions. That result is why the application checks the evidence before issuing a quote.

The **1.44 GiB** export verified 35 files and ran on an RTX 3050 Laptop GPU with an empty Hugging Face cache. All scores are from **synthetic cases with a fictional catalog**. See the [evaluation methodology](docs/BENCHMARKS.md) and [recorded metrics](benchmarks/results.json).

## Iteration 2: Qwen2.5-3B

The 3B experiments used a frozen, nested NF4-quantized [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) base with BF16 compute. Rank-8 LoRA trained **1,843,200 parameters** on the `q_proj` and `v_proj` layers. The first full run made 180 updates from 720 examples. A second run continued that adapter for 120 updates using 288 new examples and 192 from the earlier training set.

| Synthetic evaluation | 3B base | First adapter | Refined adapter |
|---|---:|---:|---:|
| Exact plans on validation | 69 / 144 | 118 / 144 | 139 / 144 |
| Fresh quote suite | 49 / 60 | 60 / 60 | 60 / 60 |
| Harder quote suite | 68 / 144 | 140 / 144 | 139 / 144 |
| Exact plans on separate unseen wording | — | 101 / 144 | 118 / 144 |

In the separate acceptance suite, both adapters correctly answered 144 genuine quote requests but also quoted on 12 requests that asked for something else. Replaying the results with the intent check removed those 12 unsolicited quotes without losing a valid one. Direct calculation recovered all correct quotes on the 96 answerable harder cases. These results led to the CPU quote path.

The [3B training guide](docs/QWEN25_PLANNER_3H.md) shows how to check the data, continue the refined adapter for three hours, and compare checkpoints. The timed run uses 11,088 training examples and holds out 224 validation and 224 test prompts. The table above reports the shorter runs.

## Reproduce the 0.6B benchmark

Run these from the repository root in Bash (including Bash in WSL). With Python 3.10+, you can check the calculation, retrieval and scoring code without downloading a model:

```bash
bash scripts/prepare_benchmarks.sh
python lab06/evaluate_planner.py --split test --check
python lab08/evaluate_quotes.py --check
```

These checks supply known-correct selections. To benchmark actual model output, use a CUDA-enabled PyTorch environment with Transformers, PEFT, Accelerate, Hugging Face Hub, Tokenizers and Safetensors. Cache the base model locally and supply a trained adapter. The [training walkthrough](docs/EXPERIMENTS.md#train-the-final-planner) shows how to build one.

```bash
adapter=lab09/outputs/lab09/adapter
HF_HUB_OFFLINE=1 python lab06/evaluate_planner.py --split test --adapter "$adapter"
HF_HUB_OFFLINE=1 python lab08/evaluate_quotes.py --adapter "$adapter"
HF_HUB_OFFLINE=1 python scripts/fresh_quotes.py --adapter "$adapter" --output runs/fresh-0.6b.json
```

The recorded runs used Ubuntu 22.04 under WSL2, Python 3.10, PyTorch 2.10.0+cu128, Transformers 5.20.1 and PEFT 0.21.2. Weights are stored separately from source. To copy the runtime and local weights into a movable folder, follow the [offline export guide](docs/OFFLINE.md).

## Project map

| Path | What to look for |
|---|---|
| [`lab05/`](lab05/) and [`lab06/`](lab06/) | Exact decimal calculation, numbered input labels, and arithmetic evaluation |
| [`lab07/`](lab07/) and [`lab09/`](lab09/) | Training the indexed planner and continuing LoRA training |
| [`lab08/`](lab08/) | SKU lookup, price-sheet data, evidence checks, and quote evaluation |
| [`lab10/`](lab10/) | Building and running the offline export |
| [`scripts/`](scripts/) | CPU quote CLI, 3B training and comparison, and saved-run replay |
| [`benchmarks/`](benchmarks/) | Recorded metrics and the fixed 60-case comparison set |
