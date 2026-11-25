"""Copy the tested Qwen snapshot, Lab 09 adapter and pilot into a movable folder."""

import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

from runtime.run import read_json, sha256, write_json

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
MODEL = "Qwen/Qwen3-0.6B"
RUNTIME = HERE / "runtime"
PACKAGES = ("torch", "transformers", "peft", "accelerate", "huggingface-hub", "tokenizers", "safetensors")
PROMPT_SHA = "8db79f3bc3d8b9ee3ad36d8b4896a43f2a80cbee2a78f69c52c60cd70031c476"


def check_evidence(adapter, arithmetic, quotes):
    training = adapter.parent / "training_config.json"
    summary = adapter.parent / "training_summary.json"
    config, trained = read_json(training), read_json(summary)
    a, q = read_json(arithmetic), read_json(quotes)
    if config["model"] != MODEL or trained["status"] != "complete" or Path(trained["adapter"]).resolve() != adapter:
        raise ValueError("The adapter must come from a completed Lab 09 training run.")
    if config["prompt_sha256"] != PROMPT_SHA or a["prompt_sha256"] != PROMPT_SHA:
        raise ValueError("The training and arithmetic reports must use the frozen planner prompt.")
    if any(row["model"] != MODEL or (PROJECT / row["adapter"]).resolve() != adapter for row in (a, q)):
        raise ValueError("Both benchmark reports must refer to the selected Lab 09 adapter.")
    if (a["status"], a["split"], a["all"]["cases"], a["all"]["pass"], a["all"]["exact_selections"]) != (
        "complete", "test", 224, 224, 224,
    ) or a["lab04_split_sha256"] != sha256(RUNTIME / "lab04/data/test.jsonl"):
        raise ValueError("The arithmetic report must be the 224/224 result on the frozen test split.")
    if (q["cases"], q["correct_retrieval_or_no_match"], q["correct_cited_quotes"], q["expected_clarifications"],
            q["wrong_emitted_quotes"]) != (480, 480, 432, 48, 0):
        raise ValueError("The quote report must pass all 432 quotes and 48 clarifications, with no wrong quotes.")
    if q["price_passage_sha256"] != sha256(RUNTIME / "lab08/price_passages.jsonl"):
        raise ValueError("The quote report must use the bundled price catalog.")
    revision = config.get("model_revision")
    if revision is not None and (type(revision) is not str or not re.fullmatch(r"[0-9a-f]{40}", revision)):
        raise ValueError("Invalid model revision in the training config.")
    reports = {"training-config.json": training, "training-summary.json": summary,
               "arithmetic-metrics.json": arithmetic, "quote-metrics.json": quotes}
    return revision, reports


def check_models(snapshot, adapter):
    required = (snapshot / "config.json", snapshot / "tokenizer.json", snapshot / "tokenizer_config.json",
                adapter / "adapter_config.json", adapter / "adapter_model.safetensors")
    for path in required:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing model or tokenizer file: {path}")
    base_config = read_json(snapshot / "config.json")
    if base_config.get("model_type") != "qwen3" or base_config.get("quantization_config"):
        raise ValueError("Expected the unquantized Qwen3 base snapshot.")
    adapter_config = read_json(adapter / "adapter_config.json")
    if adapter_config.get("peft_type") != "LORA" or adapter_config.get("base_model_name_or_path") != MODEL:
        raise ValueError(f"Expected the LoRA adapter for {MODEL}.")
    index_file = snapshot / "model.safetensors.index.json"
    weights = set(read_json(index_file)["weight_map"].values()) if index_file.is_file() else {"model.safetensors"}
    if not weights or any(Path(name).name != name or not name.endswith(".safetensors")
                          or not (snapshot / name).is_file() or not (snapshot / name).stat().st_size for name in weights):
        raise ValueError("The cached Safetensors checkpoint is incomplete.")


def copy_model(source, destination):
    destination.mkdir(parents=True)
    for path in sorted(source.iterdir()):
        if path.is_file() and not path.name.startswith(".") and (
            path.suffix in {".safetensors", ".json", ".txt", ".jinja", ".model"}
            or path.name in {"LICENSE", "LICENSE.md", "NOTICE", "README.md"}
        ):
            # Actual bytes, including the targets of Hugging Face cache links.
            shutil.copy2(path, destination / path.name, follow_symlinks=True)


def export(output, snapshot, adapter, reports, package_versions, revision):
    check_models(snapshot, adapter)
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output already exists. Choose a new --output-dir: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="quote-pilot-building-", dir=output.parent) as folder:
        stage = Path(folder) / "bundle"
        shutil.copytree(RUNTIME, stage, ignore=shutil.ignore_patterns("__pycache__", "runs"))
        copy_model(snapshot, stage / "models/base")
        copy_model(adapter, stage / "models/adapter")
        (stage / "reports").mkdir()
        for name, path in reports.items():
            shutil.copy2(path, stage / "reports" / name)
        files = {path.relative_to(stage).as_posix(): {"bytes": path.stat().st_size, "sha256": sha256(path)}
                 for path in sorted(stage.rglob("*")) if path.is_file()}
        write_json(stage / "manifest.json", {
            "bundle_version": 1, "base_model": MODEL, "base_snapshot_revision": revision,
            "adapter_source": adapter.parent.name, "inference_dtype": "float16", "device": "cuda:0",
            "quantized": False, "merged": False, "python": sys.version.split()[0],
            "python_packages": package_versions, "files": files,
        })
        stage.rename(output)
    size = sum(entry["bytes"] for entry in files.values()) / 2**30
    print(f"Built {output} ({size:.2f} GiB). Verify and smoke-test with run.py.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "releases/quote-pilot-v1")
    parser.add_argument("--adapter", type=Path, default=PROJECT / "lab09/outputs/two-hour-20261120-113350/adapter")
    parser.add_argument("--arithmetic-metrics", type=Path,
                        default=PROJECT / "lab06/runs/planner-20261120T133048483562Z/metrics.json")
    parser.add_argument("--quote-metrics", type=Path,
                        default=PROJECT / "lab08/runs/quote-rag-20261120T173832833471Z/metrics.json")
    args = parser.parse_args()
    try:
        output = args.output_dir.expanduser().absolute()
        if output.exists() or output.is_symlink():
            raise ValueError(f"Output already exists. Choose a new --output-dir: {output}")
        adapter = args.adapter.resolve()
        revision, reports = check_evidence(adapter, args.arithmetic_metrics, args.quote_metrics)
        versions = {name: version(name) for name in PACKAGES}
        from huggingface_hub import snapshot_download
        snapshot = Path(snapshot_download(MODEL, revision=revision, local_files_only=True))
        cached_revision = snapshot.name if re.fullmatch(r"[0-9a-f]{40}", snapshot.name) else revision
        if revision and cached_revision != revision:
            raise ValueError("The cached snapshot revision differs from the training configuration.")
        print(f"Copying the cached Qwen snapshot and Lab 09 adapter to {output} ...", flush=True)
        export(output, snapshot, adapter, reports, versions, cached_revision)
    except (OSError, ValueError, KeyError, PackageNotFoundError) as exc:
        parser.exit(2, f"Release could not be built: {exc}\n")


if __name__ == "__main__":
    main()
