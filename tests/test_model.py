from pathlib import Path

import pytest
from transformers import PreTrainedModel

from llm_posttrain import load_model


@pytest.fixture
def model(base_model_dir: Path) -> PreTrainedModel:
    return load_model(base_model_dir)


def test_model_load(model: PreTrainedModel) -> None:
    assert model is not None
