"""decodes output logits into corresponding tokens
to construct textual output"""

import torch
from transformers import PreTrainedTokenizerBase


def decode_logits(
    output_logits: torch.Tensor, tokenizer: PreTrainedTokenizerBase
) -> str | list[str]:

    last_token_logits = output_logits[:, -1, :]
    next_token_ids = torch.argmax(last_token_logits, dim=-1)

    if output_logits.numel() == 0:
        raise IndexError("Total number of elements in logit is zero")
    elif output_logits.numel() == 2:
        raise IndexError("Unbatched (2D) Logits are not supported")
    decoded = tokenizer.decode(next_token_ids)

    return decoded
