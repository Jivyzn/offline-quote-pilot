# Model, fine-tuning, and training data

[Project overview](../README.md) · [Experiment log](EXPERIMENTS.md) · [Retrieval and quote pipeline](RETRIEVAL.md)

The published baseline is **Qwen3-0.6B + the Lab 09 LoRA adapter**. The base checkpoint stays frozen. The adapter learns to return a calculator operation and numbered input labels. It does not learn catalog prices or directly generate the final quote.

## Base model and parameter accounting

| Property | Value |
|---|---|
| Upstream checkpoint | [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B), a pretrained and post-trained causal language model |
| Layers and hidden width | 28 decoder layers; hidden size 1,024; MLP intermediate width 3,072 |
| Attention | Grouped-query attention: 16 query heads, 8 key/value heads, 128 dimensions per head |
| Vocabulary and embeddings | 151,936 configured vocabulary entries; tied input and output embeddings |
| Context | Upstream model card lists 32,768 tokens. The public config separately sets `max_position_embeddings` to 40,960; the pilot does not benchmark either limit. |
| Parameters in the local wrapped training model | **597,196,800** total: **596,049,920** frozen base and **1,146,880** trainable LoRA parameters (**0.1920%**) |
| What the export contains | Unmerged base checkpoint, adapter, tokenizer, code, price catalog, reports and manifest |

Architecture fields come from the [upstream model card](https://huggingface.co/Qwen/Qwen3-0.6B) and [public config](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json). The exact local counts come from the Lab 09 PEFT training log. The frozen count is the reported total minus the adapter. The model-card context specification and the config field serve different purposes; neither is the length the pilot trained on. The local training config and exporter record the base snapshot revision when available.

## What LoRA changed

Lab 07 creates a rank-8 LoRA on `q_proj` and `v_proj` in all 28 layers, with alpha 16, dropout 0.05, and `bias="none"`. Lab 09 loads that adapter for further training. Both trainers verify that only parameters named with `lora_` are trainable.

For each targeted linear layer, the effective weight is $W + (\alpha/r)BA$. Here $A$ maps the layer input to rank 8, $B$ maps rank 8 to the layer output, and $\alpha/r=2$. The base $W$ is not updated. Each pair adds $r(d_{in}+d_{out})$ trainable values:

| Projection | Input → output widths | Trainable values per layer |
|---|---:|---:|
| `q_proj` | 1,024 → 2,048 (16 × 128) | 24,576 |
| `v_proj` | 1,024 → 1,024 (8 × 128) | 16,384 |
| Both, across 28 layers | 56 targeted matrices | **1,146,880 parameters in 112 adapter tensors** |

All 112 adapter tensors changed in the recorded Lab 09 run. The base weights were loaded unquantized, in **BF16 for training** on the measured GPU; the trainable adapter parameters were kept in **FP32**. The trainers fall back to FP16 with gradient scaling when BF16 is unavailable. Inference loads the unquantized base in **FP16** and attaches the saved adapter. This was LoRA, not quantized LoRA or full-model fine-tuning.

## Training settings

| Setting | Lab 06 / Lab 07 | Lab 09 |
|---|---|---|
| Starting weights | Frozen Qwen plus a fresh adapter in each experiment | Frozen Qwen plus the **Lab 07** adapter |
| Optimizer | AdamW, weight decay 0.01 | New AdamW optimizer, same weight decay |
| Base learning rate | `1e-4` | `3e-5` |
| Schedule | Linear warmup for the first 10 updates; constant afterwards | Same |
| Batch and accumulation | Microbatch 1, accumulate 4 → 4 examples per update | Same |
| Training seed and clipping | Seed 42; gradient norm clipped at 1.0 | Same |
| Memory approach | Gradient checkpointing; training KV cache disabled; CUDA GPU 0 | Same |
| Stop condition in recorded run | 900 successful updates, one pass | 120 minutes, shuffling again at dataset boundaries |
| Checkpoints | Adapter and tokenizer every 300 updates before the end | Adapter and tokenizer about every 20 minutes, plus the final save |

Lab 09 is a **warm start from adapter weights**. These checkpoints do not restore the optimizer or the exact training cursor. Training script: [`lab09/train_long.py`](../lab09/train_long.py); see also [Lab 07](../lab07/train_balanced_planner.py) and [Lab 06](../lab06/train_planner.py).

### What the model is supervised to emit

The chat template formats a system instruction and a question in which every eligible number has a label. The target is compact JSON with precisely `op`, `a`, and `b`, followed by the EOS token. For example:

```text
Price ZAR 106 [N1] per pump. Budget ZAR 1,980 [N2]. Reference 8000002 [N3].
```

```json
{"op":"max_affordable","a":"N2","b":"N1"}
```

An unsupported or missing-input case has target `{"op":null,"a":null,"b":null}`. Prompt and padding labels are set to `-100`, so cross-entropy applies only to the target plan and EOS. During gradient accumulation the loss is weighted by the number of supervised tokens in each microbatch. The planner sets `enable_thinking=False` in training and inference; generation uses greedy decoding (`do_sample=False`), left-padded inference batches, and at most 128 new tokens. The model selects inputs; the calculator produces the numeric result.

## What is in the data?

The task records are **synthetic**, generated by the scripts in this repository. The upstream base model's pretraining dataset is outside this project.

| Dataset | Actual composition and role |
|---|---|
| [Extraction](../lab02/prepare_data.py) | 5,000 train / 500 validation / 1,000 test. Targets are structured product, quantity, voltage and missing-field labels. The initial successful extraction pilot ran 100 updates on 400 exposures. |
| [Mixed tasks](../lab04/prepare_data.py) | 12,000 train / 600 validation / 600 test. Training contains 5,000 extraction replays, 1,000 flow-rate contrast records, 3,000 arithmetic records, 2,000 constraint decisions, and 1,000 known/unknown evidence records. Some scenarios have paired direct and thinking prompts. Supplied passages in this dataset do not measure retrieval. |
| [Lab 06 planner](../lab06/planner_data.py) | 3,600 train: 1,500 original arithmetic prompts from the mixed training split, 1,500 rewrites with a reference number, and 600 abstention prompts. The standard and challenge prompts in each 224-case evaluation split are paired variants; the 24 abstention cases are separate. |
| [Lab 07 planner](../lab07/balanced_data.py) | Same 3,600-case count and unchanged evaluation. Replaced the 1,500 rewrites with training layouts that permute operand/reference positions (six layouts for two operands and a reference; two for one operand and a reference). Reference magnitudes also vary. |
| [Lab 09 continuation](../lab09/long_run_data.py) | Replays 3,600 Lab 07 cases and adds 4,200: **2,400** direct budget questions, **1,200** with supplied price-sheet text, and **600** with no available price. Example generation uses seed 919. It does not read the Lab 08 catalog or evaluation predictions. |

Lab 09 generated **7,800 distinct prompts**: 4,100 affordability plans, 500 per other operation (five operations), and 1,200 abstentions. Prices are generated in integer cents (ZAR 30.00 to 1,199.99 for the new budget cases). The generator includes exact multiples, one cent short, below one unit price, and amounts above a whole-unit boundary. Gold label order comes from template field order and is checked by running the calculator. The underlying Lab 04 data audit verifies file hashes and checks scenario-group and enquiry separation across splits.

## Recorded runs

| Run | Updates | Example exposures | Longest training prompt + target | Training time | Peak CUDA tensor allocation |
|---|---:|---:|---:|---:|---:|
| Lab 06 | 900 | 3,600 | 382 tokens | 865.014 s | 1,969.8 MiB |
| Lab 07 | 900 | 3,600 | 396 tokens | 883.609 s | 1,998.8 MiB |
| Lab 09 | **7,074** | **28,296** | 398 tokens | **7,200.433 s** | **2,002.0 MiB** |

An exposure counts each time a record was processed. Lab 09 therefore ran about **3.63 passes** over its 7,800 prompts. Its first and last logged update losses were about $7.22\times10^{-6}$ and $6.55\times10^{-8}$; these are two training windows from a warm-start run, not estimates of test accuracy. Peak allocation is PyTorch's allocated GPU tensor memory, not total GPU memory or system RAM. The measured environment was an RTX 3050 Laptop GPU (4 GiB) with Ubuntu 22.04 under WSL2, Python 3.10, PyTorch 2.10.0+cu128, Transformers 5.20.1, and PEFT 0.21.2.

See [machine-readable training run summaries](../benchmarks/training-runs.json) for dataset hashes and full-precision loss values, and [benchmark methodology](BENCHMARKS.md) for evaluation results. To reproduce the training command, use the [experiment log](EXPERIMENTS.md#train-the-final-planner).
