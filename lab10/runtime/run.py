"""Run the frozen quote and arithmetic pilot from this bundle."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "models" / "base"
ADAPTER = ROOT / "models" / "adapter"
QUOTE_SCRIPT = ROOT / "lab08" / "evaluate_quotes.py"
ARITHMETIC_SCRIPT = ROOT / "lab06" / "evaluate_planner.py"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify():
    files = read_json(ROOT / "manifest.json")["files"]
    for name, expected in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid path in bundle manifest: " + name)
        path = ROOT / relative
        if not path.is_file() or not path.resolve().is_relative_to(ROOT):
            raise ValueError("Missing bundle file: " + name)
        if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError("Bundle file changed: " + name)
    print(f"Verified {len(files)} bundle files against their SHA-256 checksums.", flush=True)


def launch(script, *args, capture=False):
    with TemporaryDirectory(prefix="quote-pilot-empty-hf-") as cache:
        env = dict(os.environ, HF_HOME=cache, HF_HUB_CACHE=str(Path(cache) / "hub"),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
        env.pop("HUGGINGFACE_HUB_CACHE", None)
        env.pop("TRANSFORMERS_CACHE", None)
        cmd = [sys.executable, str(script), "--model", str(BASE), "--adapter", str(ADAPTER), *args]
        return subprocess.run(cmd, cwd=ROOT, env=env, check=True, text=True, capture_output=capture)


def smoke():
    verify()
    question = ("Give the most whole BP-109 pumps I can afford before charges. "
                "Spending limit: ZAR 20,893.60. Ticket 4227.")
    quote = json.loads(launch(QUOTE_SCRIPT, "--question=" + question, capture=True).stdout)["result"]
    if (quote["status"], quote["answer"], quote["unit"], quote["sources"]) != (
        "quoted", 49, "pumps", ["BP-109-CURRENT"],
    ):
        raise ValueError(f"Expected the bundled model to quote 49 pumps from BP-109-CURRENT; got {quote}.")
    unclear = "How many BP-802 pumps with a budget of ZAR 1,980? Ref 310010."
    result = json.loads(launch(QUOTE_SCRIPT, "--question=" + unclear, capture=True).stdout)["result"]
    if (result["status"], result["answer"], result["reason"]) != (
        "needs_clarification", None, "multiple_current_price_sheets",
    ):
        raise ValueError(f"Expected clarification for conflicting price sheets; got {result}.")
    print(json.dumps({"status": "offline_smoke_passed", "quote": quote, "clarification": result}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (("quote", "Answer one question using the bundled price catalog."),
                              ("calculate", "Run one arithmetic enquiry with explicit inputs.")):
        child = commands.add_parser(name, help=description)
        child.add_argument("question")
    commands.add_parser("verify", help="Check the bundle files on CPU.")
    commands.add_parser("smoke", help="Verify files and run a small offline GPU check.")
    benchmark = commands.add_parser("benchmark", help="Reproduce one frozen benchmark offline.")
    benchmark.add_argument("suite", choices=("quotes", "arithmetic"))
    args = parser.parse_args()
    try:
        if args.command == "verify":
            verify()
        elif args.command == "smoke":
            smoke()
        elif args.command == "quote":
            launch(QUOTE_SCRIPT, "--question=" + args.question)
        elif args.command == "calculate":
            launch(ARITHMETIC_SCRIPT, "--question=" + args.question)
        elif args.suite == "quotes":
            launch(QUOTE_SCRIPT)
        else:
            launch(ARITHMETIC_SCRIPT, "--split", "test")
    except subprocess.CalledProcessError as exc:
        if exc.stderr:
            print(exc.stderr, file=sys.stderr, end="")
        return exc.returncode
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Bundle check failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
