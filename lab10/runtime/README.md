# Quote pilot v1

This is the frozen quote and arithmetic prototype. It contains the original Qwen3-0.6B checkpoint, the trained Lab 09 LoRA, the tokenizer, the guarded quote runner, the fictional catalog, and the benchmark reports. The checkpoint and adapter are stored separately. Inference loads the base in unquantized FP16 and attaches the adapter before generation, as in the benchmark.

The export requires the existing CUDA-enabled Python environment, or a compatible one on another machine. See `manifest.json` for the Python and package versions recorded during export. The model, tokenizer, catalog and application are all local; a Hugging Face account, API key, network connection, or existing Hugging Face cache is unnecessary for inference.

```bash
python run.py smoke
python run.py quote 'Give the most whole BP-109 pumps I can afford before charges. Spending limit: ZAR 20,893.60. Ticket 4227.'
python run.py calculate 'A pump delivers 20 litres per minute. What is its rate in litres per hour?'
```

The smoke check verifies the file hashes and runs the previously failing BP-109 calculation with a fresh empty Hugging Face cache. It expects **49 pumps** with the `BP-109-CURRENT` citation. It also checks that conflicting price sheets trigger clarification.

The original measurements are in `reports/`. To rerun the same suites from the copied model files:

```bash
python run.py benchmark arithmetic
python run.py benchmark quotes
```

The arithmetic test passed 224/224, including 24 expected abstentions. The quote regression passed 432/432 answerable requests and 48/48 expected clarifications, with zero wrong quotes. These are results on synthetic enquiries, not measurements from a live business.

In the quote workflow, the application retrieves one current price sheet by SKU and verifies a budget from the question. The model selects the labelled inputs, and the calculator divides the budget by the unit price and rounds down to a whole pump count. A quote requires the model's selection to match the verified inputs. Quote amounts exclude additional charges. Missing, stale, and conflicting evidence yields a request for clarification. The arithmetic command is a separate tool for quantities and prices explicitly stated in the user's question.

Copy the entire bundle folder to move the pilot. It can be checked with `python run.py verify` from the new location. The included original catalog is frozen for the benchmark; build a new version and retest before using another price book.
