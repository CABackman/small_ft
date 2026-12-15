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
