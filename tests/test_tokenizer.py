from pathlib import Path

import pytest
from transformers import PreTrainedTokenizerBase

from llm_posttrain import load_tokenizer, tokenize_string


@pytest.fixture(scope="module")
def tokenizer(base_model_dir: Path) -> PreTrainedTokenizerBase:
    return load_tokenizer(base_model_dir)


@pytest.mark.parametrize(
    ("text"),
    ["text", "", "here is more text \n second row", "??? !!! £"],
    ids=["plain", "empty", "multirow", "special chars"],
)
def test_tokenizer(text: str, tokenizer: PreTrainedTokenizerBase) -> None:
    token_ids = tokenize_string(text, tokenizer)
    assert token_ids is not None
    return None
