import os
from pathlib import Path
from types import ModuleType

import pytest
import torch
import transformers


@pytest.mark.parametrize(
    ("package_name", "version"),
    [(torch, "2.15.0+cpu"), (transformers, "5.27.1")],
    ids=["torch", "transformers"],
)
def test_imports(package_name: ModuleType, version: str) -> None:
    assert package_name.__version__ == version


@pytest.fixture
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


@pytest.mark.parametrize(
    "file_name",
    [
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
    ],
)
def test_base_model_files_exist(base_model_dir: Path, file_name: str) -> None:
    assert base_model_dir.joinpath(file_name).is_file()


@pytest.mark.parametrize(("text"), [None])
def test_loop(text: str) -> None:
    return None
