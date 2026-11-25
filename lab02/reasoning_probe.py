"""Small qualitative reasoning check, separate from the extraction benchmark."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from lab03_utils import probe_answer_matches, separate_qwen_final, strip_single_json_fence

ROOT = Path(__file__).resolve().parent
CASES = [
    {
        "id": "total-flow",
        "question": "There are 23 identical pumps. Each supplies 12 litres per minute. If all operate together, what is their combined flow rate?",
        "expected_answer": 276,
        "expected_unit": "L/min",
    },
    {
        "id": "whole-pump-count",
        "question": "A system needs at least 150 litres per minute. Each pump supplies 40 litres per minute. What is the minimum whole number of pumps required?",
        "expected_answer": 4,
        "expected_unit": "pumps",
    },
    {
        "id": "compatibility",
        "question": (
            "Use only these fictional specifications. P12 needs 12 V, supplies 8 L/min, and is intermittent only. "
            "P24 needs 24 V, supplies 16 L/min, and supports continuous operation. "
            "The customer has only a 12 V supply and needs continuous operation at no less than 10 L/min. "
            "Which product satisfies all three requirements? Use the answer P12, P24, or neither."
        ),
        "expected_answer": "neither",
        "expected_unit": "",
    },
    {
        "id": "insufficient-information",
        "question": "A customer needs 6 pumps, but no unit price or price list is provided. What is the total cost? Use null for the answer if it cannot be determined.",
        "expected_answer": None,
        "expected_unit": "",
    },
]
INSTRUCTIONS = (
    "Solve the customer's problem using the information given. Do not invent missing facts. "
    "Return your final answer as a raw JSON object with exactly these keys: answer, unit, explanation. "
    "answer should be a JSON number, one of the requested product labels, or null. "
    "unit should be L/min, pumps, or an empty string as appropriate. "
    "explanation should be one brief, checkable calculation or justification."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("direct", "thinking", "both"), default="thinking")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("Token budget must be positive.")
    directory = args.output_dir or ROOT / "runs" / ("reasoning-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    directory.mkdir(parents=True, exist_ok=False)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise SystemExit("Activate your CUDA-enabled project environment.")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map={"": 0})
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
    model.eval()
    modes = (False, True) if args.mode == "both" else (args.mode == "thinking",)
    rows = []
    print("Four reasoning probes; 16-bit weights, no manual GPU memory cap.", flush=True)
    for thinking in modes:
        for index, case in enumerate(CASES):
            torch.manual_seed(args.seed + index)
            messages = [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": case["question"]}]
            inputs = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                enable_thinking=thinking, return_dict=True, return_tensors="pt",
            ).to("cuda")
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=0.6 if thinking else 0.7,
                    top_p=0.95 if thinking else 0.8,
                    top_k=20,
                    min_p=0.0,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=tokenizer.eos_token_id,
                )
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            ids = output[0, inputs["input_ids"].shape[1]:].tolist()
            final = separate_qwen_final(ids, tokenizer, thinking)
            candidate, fence_removed = strip_single_json_fence(final["final_answer"])
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                parsed = None
            correct = probe_answer_matches(parsed, case["expected_answer"], case["expected_unit"])
            row = {
                "id": case["id"], "thinking_enabled": thinking,
                "question": case["question"], "expected_answer": case["expected_answer"],
                "expected_unit": case["expected_unit"], **final,
                "generated_tokens": len(ids), "max_new_tokens": args.max_new_tokens,
                "seconds": round(seconds, 3), "markdown_fence_removed_for_diagnostic": fence_removed,
                "diagnostic_answer_and_unit_correct": correct,
                "raw_output": tokenizer.decode(ids, skip_special_tokens=False),
            }
            rows.append(row)
            with (directory / "progress.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps({key:value for key,value in row.items() if key != "raw_output"}, indent=2), flush=True)
    report = {
        "notice": "Four visible teaching probes. Not a held-out reasoning benchmark or evidence of general capability. Explanations require inspection.",
        "model": args.model, "adapter": str(args.adapter) if args.adapter else None,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "precision": "float16, unquantized base",
        "generation": {"do_sample": True, "direct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
                       "thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                       "max_new_tokens": args.max_new_tokens},
        "mode": args.mode, "seed": args.seed, "results": rows,
    }
    path = directory / "reasoning_probe.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nProbe report:", path)
    print("If final_channel_found is false, no final answer was available within this generation budget.")


if __name__ == "__main__":
    main()
