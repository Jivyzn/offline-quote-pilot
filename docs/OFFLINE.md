# Export a local offline bundle

Prepare benchmark data first with `bash scripts/prepare_benchmarks.sh`. Use a compatible CUDA Python environment with the Qwen3-0.6B checkpoint cached locally and the completed Lab 09 adapter saved on disk.

```bash
HF_HUB_OFFLINE=1 python lab10/build_release.py \
  --adapter path/to/adapter \
  --arithmetic-metrics path/to/arithmetic/metrics.json \
  --quote-metrics path/to/quotes/metrics.json
python releases/quote-pilot-v1/run.py smoke
```

Supply the original held-out arithmetic and quote regression reports for that adapter, not reports emitted from an already-exported bundle. The exporter checks the reports, copies actual checkpoint files (rather than cache links), and writes a manifest with file hashes and runtime package versions.

For quoting and running additional tests from the bundle, see the [bundled runtime guide](../lab10/runtime/README.md). Moving the bundle to another machine still requires a compatible Python/CUDA environment.
