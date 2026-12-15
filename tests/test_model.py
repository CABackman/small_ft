import pytest
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from llm_posttrain import forward_pass, tokenize_string


def test_model_load(model: PreTrainedModel) -> None:
    assert model is not None


@pytest.mark.parametrize(
    ("text"),
    ["hello!", "What is your name?", "what is 3+3?", "bleh"],
    ids=["plain", "question", "math", "nonensense"],
)
def test_forward_pass(
    text: str, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase
) -> None:
    tokenized = tokenize_string(text, tokenizer)
    output_logits = forward_pass(torch.tensor([tokenized], dtype=torch.long), model)

    # tests output
    assert output_logits.shape == (1, len(tokenized), model.config.vocab_size)
    assert torch.isfinite(output_logits).all()
