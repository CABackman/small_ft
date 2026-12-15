"""decodes output logits into corresponding tokens
to construct textual output"""

import torch
from transformers import PreTrainedTokenizerBase


def decode_logits(
    output_logits: torch.Tensor, tokenizer: PreTrainedTokenizerBase
) -> (str | list[str]):
    token_pred = torch.argmax(output_logits[:, -1, :], dim=-1)
    decoding = tokenizer.decode(token_pred)

    return decoding
