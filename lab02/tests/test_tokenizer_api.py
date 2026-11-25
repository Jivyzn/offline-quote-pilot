"""Offline API regression checks using a tiny local tokenizer, not model weights."""

import importlib.util
import json
import unittest

from lab03_utils import build_training_example
from task import messages_for

HAS_TOKENIZER_DEPENDENCIES = all(
    importlib.util.find_spec(name) is not None
    for name in ("transformers", "tokenizers", "jinja2")
)


@unittest.skipUnless(HAS_TOKENIZER_DEPENDENCIES, "Requires transformers, tokenizers and jinja2; no downloads needed.")
class TokenizerAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        backend = Tokenizer(WordLevel(
            {"[UNK]": 0, "[EOS]": 1, "system": 2, "user": 3, "assistant": 4},
            unk_token="[UNK]",
        ))
        backend.pre_tokenizer = Whitespace()
        template = (
            "{% for message in messages %}{{ message['role'] + ' ' + message['content'] + ' ' }}{% endfor %}"
            "{% if add_generation_prompt %}assistant{% endif %}"
        )
        cls.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]", chat_template=template,
        )

    def setUp(self):
        self.record = {
            "id": "train-api-check", "enquiry": "Please quote six 12-volt pumps.",
            "expected": {"product": "pump", "quantity": 6, "voltage_v": 12, "missing_details": ["required flow rate"]},
        }

    def test_real_batch_encoding_keys_are_never_used_as_token_ids(self):
        encoded = self.tokenizer.apply_chat_template(
            messages_for(self.record["enquiry"]), tokenize=True,
            add_generation_prompt=True, enable_thinking=False, return_dict=True,
        )
        self.assertIn("input_ids", list(encoded))
        self.assertTrue(all(type(key) is str for key in list(encoded)))
        example = build_training_example(self.tokenizer, self.record)
        self.assertTrue(all(type(token) is int for token in example["input_ids"]))
        self.assertEqual(example["input_ids"][:example["prompt_tokens"]], encoded["input_ids"])

    def test_answer_is_supervised_without_prompt_or_eos_masking_errors(self):
        example = build_training_example(self.tokenizer, self.record)
        start = example["prompt_tokens"]
        target = json.dumps(self.record["expected"], separators=(",", ":"))
        expected_answer_ids = self.tokenizer.encode(target, add_special_tokens=False) + [self.tokenizer.eos_token_id]
        self.assertEqual(example["labels"][:start], [-100] * start)
        self.assertEqual(example["labels"][start:], expected_answer_ids)
        self.assertEqual(len(example["labels"]), len(example["input_ids"]))


if __name__ == "__main__":
    unittest.main()
