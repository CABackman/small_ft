import pytest
import torch
from transformers import PreTrainedModel

from llm_posttrain import training_step


@pytest.mark.parametrize(
    "dummy_ids", [torch.tensor([[1, 2], [3, 4]], dtype=torch.long)]
)
def test_gradient_pass(
    model: PreTrainedModel,
    dummy_ids: torch.Tensor,
) -> None:
    input_ids = dummy_ids[:, :-1]
    output_ids = dummy_ids[:, 1:]

    loss = training_step(input_ids, output_ids.squeeze(-1), model)

    assert type(loss) is torch.Tensor
    assert torch.isfinite(loss)

    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None for g in grads)
    assert all(torch.isfinite(g).all() for g in grads if g is not None)

    model.zero_grad()
