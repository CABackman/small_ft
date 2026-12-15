"""Script completes a forward pass through the QWEN model
given a set of inputs. Raw logits alone are returned"""

from typing import cast

import torch
from transformers import PreTrainedModel


def forward_pass(tokens: torch.Tensor, model: PreTrainedModel) -> torch.Tensor:
    outputs = model(input_ids=tokens)

    if outputs.logits.shape[1] == 0:
        raise ValueError(f"unsupported shape of logits: {outputs.logits.shape}")

    return cast(torch.Tensor, outputs.logits)  # to satisfy mypy
