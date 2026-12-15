"""decodes output logits into corresponding tokens
to construct textual output"""

import torch
from transformers import PreTrainedTokenizerBase


def decode_logits(
    output_logits: torch.Tensor, tokenizer: PreTrainedTokenizerBase
) -> str | list[str]:
    token_pred = torch.argmax(output_logits[:, -1, :], dim=-1)
 
    if output_logits.numel() == 0:
        raise IndexError("Total number of elements in logit is zero")
    
    decoding = tokenizer.decode(int(token_pred[0].item()))
    return decoding
