# Three-hour Qwen2.5-3B planner experiment

Continue a refined `Qwen/Qwen2.5-3B-Instruct` adapter from the repository root. This is for the planner that selects an operation and numbered operands. Use the [CPU quote pilot](QUOTE_PILOT_CPU.md) for the standalone affordability command.

The scripts use a CUDA-enabled Python environment with PyTorch, Transformers, PEFT, Accelerate, Hugging Face Hub, and bitsandbytes. Training uses a locally cached model revision and an existing adapter. Pass the adapter directory, with its `training_config.json` in its parent directory. The adapter and cache can stay in an older checkout when you run from a fresh one.

The trainer verifies 11,088 synthetic training examples: 10,080 generated from new wording patterns and 1,008 replayed from the previous training recipes. Validation and the new held-out test each contain another 224 examples with different wording patterns. The reference calculator verifies the expected operations and operands against independently computed answers. Numeric values and reference IDs vary within each wording pattern. These sets do not measure live customer performance.

Verify the data without model weights or CUDA:

```bash
python3 scripts/train_qwen25_planner_long.py check
python3 scripts/replay_qwen25_quote_intent.py --check
```

If you are building the starting adapter from the cached base, run `HF_HUB_OFFLINE=1 python scripts/train_qwen25_quote_qlora.py --steps 180 --accum 4`. Copy the printed adapter path and pass it as `--anchor` to `HF_HUB_OFFLINE=1 python scripts/refine_qwen25_quote_qlora.py train`. Use the refinement's printed adapter path for the timed run below.

```bash
anchor=/path/to/refined/adapter
run="runs/qwen25-3b-planner-3h-$(date -u +%Y%m%dT%H%M%SZ)"
HF_HUB_OFFLINE=1 python -u scripts/train_qwen25_planner_long.py train \
  --anchor "$anchor" --output-dir "$run" --minutes 180
```

The frozen 4-bit NF4 base and trainable LoRA weights stay on `cuda:0`. The RTX 3050 run inherits the original rank, target projections and bfloat16 compute from the saved adapter and run configuration. The trainer tests a forward and backward pass with long prompts to choose 4, 2, or 1 examples per GPU pass. It accumulates eight examples' gradients per AdamW update. The default peak learning rate is `2e-5`; it warms up over 20 updates and decays by elapsed time. Only the JSON plan and end token contribute to the loss.

The clock starts after loading, tokenization, and GPU calibration. The loop checks the deadline between completed optimizer updates, so the current update may finish just past 180 minutes. The log includes loss, elapsed time, examples per second and CUDA memory. In another WSL terminal, `watch -n 2 nvidia-smi` shows live GPU use. Keep Windows awake and leave the training session running.

The run saves an adapter after the first update, every 30 minutes, and at the end. `Ctrl+C` requests a stop after the current update and writes the final adapter. A timed snapshot preserves adapter weights and metadata; it can start a new run with a fresh optimizer. At completion, check `training_summary.json` and `adapter/` in `$run`. The original refined adapter remains available for comparison.

First compare the candidate on the new validation split. The report records exact plans, per-operation scores, fixed cases and regressions. You can use `--suite prior_unseen` to check the older unseen wording suite. Use `--suite test` once you have chosen the candidate to report on the new held-out wording.

```bash
HF_HUB_OFFLINE=1 python -u scripts/train_qwen25_planner_long.py compare \
  --anchor "$anchor" --candidate "$run/adapter" --suite validation
```
