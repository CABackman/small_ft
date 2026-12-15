import os
from pathlib import Path

import pytest
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from llm_posttrain import load_model, load_tokenizer


@pytest.fixture(scope="module")
def base_model_dir() -> Path:
    env_dir = os.environ.get("BASE_MODEL_DIR")
    if env_dir:
        model_dir = Path(env_dir)
    else:
        # set default path in hf cache
        model_dir = Path(
            "/home/ubuntu/.cache/huggingface/hub/"
            "models--Qwen--Qwen2.5-0.5B/"
            "snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987"
        )

    # confirm that the path leads to a directory
    if not model_dir.is_dir():
        pytest.skip("BASE_MODEL_DIR is not a directory")

    return model_dir


@pytest.fixture(scope="module")
def model(base_model_dir: Path) -> PreTrainedModel:
    return load_model(base_model_dir)


@pytest.fixture(scope="module")
def tokenizer(base_model_dir: Path) -> PreTrainedTokenizerBase:
    return load_tokenizer(base_model_dir)
