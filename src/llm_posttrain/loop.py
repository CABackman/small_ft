"""Starting to implement training loop for LLM FT"""

import torch
from transformers import PreTrainedModel

from llm_posttrain.forward_pass import forward_pass


def __get_loss(predicted: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cross_entropy(predicted, expected)


def training_step(
    input_ids: torch.Tensor,
    true_ids: torch.Tensor,
    model: PreTrainedModel,
) -> torch.Tensor:
    prediction_logit = forward_pass(input_ids, model)
    last_token_logits = prediction_logit[:, -1, :]
    loss = __get_loss(last_token_logits, true_ids)

    return loss
