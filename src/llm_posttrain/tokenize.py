"""
Small script to load the tokenizer from the qwen base path
and tokenise a given text string
"""

from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase


def load_tokenizer(model_dir: Path) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    return tokenizer


def tokenize_string(text: str, tokenizer: PreTrainedTokenizerBase) -> list[int]:
    if len(text) == 0:
        raise ValueError("empty strings are not supported")
    tokens = tokenizer.encode(text)
    return [int(token_id) for token_id in tokens]
