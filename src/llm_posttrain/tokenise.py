"""
Small script to load the tokeniser from the qwen base path
and tokenise a given text string
"""

from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase


def load_tokeniser(model_dir: Path) -> PreTrainedTokenizerBase:
    tokeniser = AutoTokenizer.from_pretrained(model_dir)
    return tokeniser


def tokenise_string(text: str, tokeniser: PreTrainedTokenizerBase) -> list[int]:
    tokens = tokeniser.encode(text)
    return [int(token_id) for token_id in tokens]
