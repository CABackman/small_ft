from pathlib import Path

import pytest
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from llm_posttrain import load_model, tokenize_string

def test_model_load(model: PreTrainedModel) -> None:
    assert model is not None

@pytest.mark.parametrize(
    ("text"),
    ["hello!", "What is your name?", "what is 3+3?", "bleh"],
    ids=["plain", "question", "math", "nonensense"],
)
def test_forward_pass(text: str, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> None:
    tokenized = tokenize_string(text, tokenizer)
    with torch.no_grad():
        outputs = model(input_ids=torch.tensor([tokenized]))

    # tests output
    assert outputs.logits.shape == (1, len(tokenized), model.config.vocab_size)
    assert torch.isfinite(outputs.logits).all()
