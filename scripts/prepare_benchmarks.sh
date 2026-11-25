#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f lab02/data/manifest.json ]]; then python lab02/prepare_data.py --check; else python lab02/prepare_data.py; fi
if [[ -f lab04/data/manifest.json ]]; then python lab04/prepare_data.py --check; else python lab04/prepare_data.py; fi
mkdir -p lab10/runtime/lab04/data
cp lab04/data/{manifest.json,train.jsonl,validation.jsonl,test.jsonl} lab10/runtime/lab04/data/
