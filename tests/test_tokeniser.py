from pathlib import Path

import pytest
from transformers import PreTrainedTokenizerBase

from llm_posttrain import load_tokeniser, tokenise_string


@pytest.fixture(scope="module")
def tokeniser(base_model_dir: Path) -> PreTrainedTokenizerBase:
    return load_tokeniser(base_model_dir)


@pytest.mark.parametrize(
    ("text"),
    ["text", "", "here is more text \n second row", "??? !!! £"],
    ids=["plain", "empty", "multirow", "special chars"],
)
def test_tokeniser(text: str, tokeniser: PreTrainedTokenizerBase) -> None:
    token_ids = tokenise_string(text, tokeniser)
    assert token_ids is not None
    return None
