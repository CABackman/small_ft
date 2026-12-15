"""Script completes a forward pass through the QWEN model
given a set of inputs. Raw logits alone are returned"""

from typing import cast

import torch
from transformers import PreTrainedModel


def forward_pass(tokens: torch.Tensor, model: PreTrainedModel) -> torch.Tensor:

    with torch.no_grad():
        outputs = model(input_ids=tokens)

    return cast(torch.Tensor, outputs.logits)  # to satisfy mypy
