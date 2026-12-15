import pytest
from transformers import PreTrainedTokenizerBase

from llm_posttrain import tokenize_string


@pytest.mark.parametrize(
    ("text"),
    ["text", " ", "here is more text \n second row", "??? !!! £"],
    ids=["plain", "empty", "multirow", "special chars"],
)
def test_tokenizer(text: str, tokenizer: PreTrainedTokenizerBase) -> None:
    token_ids = tokenize_string(text, tokenizer)
    assert type(token_ids) is list
    return None
