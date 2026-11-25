"""Pure Python helpers for diagnostic scoring, Qwen output, and training labels."""

from collections.abc import Mapping
import json
import math
import re

from task import messages_for, score_response


def strip_single_json_fence(text):
    text = text.strip()
    match = re.fullmatch(r"```(?:json)?[ \t]*\r?\n([\s\S]*?)\r?\n```", text, re.IGNORECASE)
    return (match.group(1).strip(), True) if match else (text, False)


def diagnostic_views(response, expected):
    """Secondary scores only: never change the stored response or strict result."""
    strict = score_response(response, expected)
    unfenced, fence_removed = strip_single_json_fence(response)
    fence_score = score_response(unfenced, expected)
    canonical_text = unfenced
    aliases_changed = 0
    if fence_score["json_valid"] and type(fence_score["parsed"]) is dict:
        value = fence_score["parsed"]
        if type(value.get("missing_details")) is list:
            labels = []
            for item in value["missing_details"]:
                if item == "required_flow_rate":
                    item = "required flow rate"
                    aliases_changed += 1
                labels.append(item)
            canonical_text = json.dumps({**value, "missing_details": labels})
    canonical_score = score_response(canonical_text, expected)
    return {
        "strict": strict,
        "without_fence": fence_score,
        "without_fence_and_known_alias": canonical_score,
        "fence_removed": fence_removed,
        "known_alias_replacements": aliases_changed,
        "canonical_diagnostic_text": canonical_text,
    }


def require_token_ids(value, source):
    """Reject dictionary keys, text, or nested/batched IDs before tensor creation."""
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{source} must be a nonempty, flat list of integer token IDs.")
    if any(type(token) is not int or token < 0 for token in value):
        raise ValueError(f"{source} contains text, nested values, or invalid token IDs.")
    return list(value)


def build_training_example(tokenizer, record):
    """Match the inference prefix exactly; supervise only answer tokens and EOS."""
    encoded = tokenizer.apply_chat_template(
        messages_for(record["enquiry"]),
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
    )
    # Transformers 5 returns BatchEncoding. Iterating it yields string keys,
    # not token IDs. Request a dictionary explicitly and select its input_ids.
    if not isinstance(encoded, Mapping) or "input_ids" not in encoded:
        raise ValueError("Chat tokenization must return a mapping containing input_ids.")
    prompt_ids = require_token_ids(encoded["input_ids"], "Prompt input_ids")
    target = json.dumps(record["expected"], separators=(",", ":"))
    answer_ids = require_token_ids(tokenizer.encode(target, add_special_tokens=False), "Answer input_ids")
    if type(tokenizer.eos_token_id) is not int or tokenizer.eos_token_id < 0:
        raise ValueError("The tokenizer must define a numerical EOS token ID.")
    answer_ids = answer_ids + [tokenizer.eos_token_id]
    ids = prompt_ids + answer_ids
    return {
        "input_ids": ids,
        "labels": [-100] * len(prompt_ids) + answer_ids,
        "case_id": record["id"],
        "prompt_tokens": len(prompt_ids),
        "answer_tokens": len(answer_ids),
    }


def separate_qwen_final(token_ids, tokenizer, thinking):
    """Use Qwen's explicit end-of-thinking token; don't guess where a final starts."""
    if not thinking:
        return {
            "final_answer": tokenizer.decode(token_ids, skip_special_tokens=True).strip(),
            "thinking_tokens": 0,
            "final_channel_found": True,
        }
    end_think_id = tokenizer.convert_tokens_to_ids("</think>")
    positions = [index for index, token in enumerate(token_ids) if token == end_think_id]
    if not positions:
        return {"final_answer": "", "thinking_tokens": len(token_ids), "final_channel_found": False}
    start = positions[-1] + 1
    return {
        "final_answer": tokenizer.decode(token_ids[start:], skip_special_tokens=True).strip(),
        "thinking_tokens": start,
        "final_channel_found": True,
    }


def probe_answer_matches(parsed, expected_answer, expected_unit):
    """Diagnostic answer/unit check only; explanation quality is assessed by a person."""
    if type(parsed) is not dict or "answer" not in parsed:
        return False
    answer = parsed["answer"]
    if type(expected_answer) in (int, float):
        correct = (
            type(answer) in (int, float)
            and (type(answer) is int or math.isfinite(answer))
            and answer == expected_answer
        )
    else:
        correct = type(answer) is type(expected_answer) and answer == expected_answer
    return correct and parsed.get("unit") == expected_unit
