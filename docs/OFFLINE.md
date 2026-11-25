# Build and verify an offline bundle

[Back to the project overview](../README.md) · [Benchmark methodology](BENCHMARKS.md)

The export packages the local Qwen3-0.6B base weights, LoRA adapter, tokenizer, quote code, price sheets, and benchmark reports. The destination machine still needs a compatible Python/CUDA environment. The completed bundle can run without a network connection or a populated Hugging Face cache.

1. **Prepare the inputs.** From the repository root, run `bash scripts/prepare_benchmarks.sh`. Make sure the base model is cached locally and that the completed Lab 09 adapter is on disk.
2. **Locate your reports.** Use the arithmetic and quote `metrics.json` files produced by the original evaluators for that adapter. Use the held-out arithmetic report and the quote regression report; reports from an already-exported bundle point to different local model paths.
3. **Build and smoke-test.** Substitute your actual paths below:

   ```bash
   HF_HUB_OFFLINE=1 python lab10/build_release.py \
     --adapter path/to/adapter \
     --arithmetic-metrics path/to/arithmetic/metrics.json \
     --quote-metrics path/to/quotes/metrics.json
   python releases/quote-pilot-v1/run.py smoke
   ```

The exporter checks the reports, copies the actual checkpoint files and records file hashes and software versions. The smoke test verifies the files and runs two cases with an empty Hugging Face cache: a **49-unit BP-109 quote** and a clarification for conflicting current price sheets.

To use or benchmark the moved bundle, follow the [runtime commands](../lab10/runtime/README.md).
