import pytest
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from llm_posttrain import decode_logits, forward_pass, tokenize_string


@pytest.mark.parametrize(
    ("text"),
    ["text", " ", "here is more text \n second row", "??? !!! £"],
    ids=["plain", "empty", "multirow", "special chars"],
)
def test_decoder(
    text: str, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase
) -> None:
    tokenized = tokenize_string(text, tokenizer)
    output_logits = forward_pass(torch.tensor([tokenized], dtype=torch.long), model)
    decoded = decode_logits(output_logits, tokenizer)

    assert type(decoded) is str
    assert isinstance(decoded, str)
    assert len(decoded) > 0

    return None


@pytest.mark.parametrize(
    ("text"),
    ["text", "", "here is more text \n second row", "??? !!! £"],
    ids=["plain", "empty", "multirow", "special chars"],
)
def test_round_trip(text: str, tokenizer: PreTrainedTokenizerBase) -> None:

    if len(text) == 0:
        with pytest.raises(ValueError):
            tokenized = tokenize_string(text, tokenizer)
    else:
        tokenized = tokenize_string(text, tokenizer)
        output = tokenizer.decode(tokenized)
        assert output == text

    return None
