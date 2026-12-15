from types import ModuleType

import pytest
import torch
import transformers


@pytest.mark.parametrize(
        ("package_name", "version"),

        [(torch, "2.15.0+cpu"),
         (transformers, "5.27.1")],
         ids=["torch", "transformers"]
)
def test_imports(package_name: ModuleType, version: str) -> None:
    assert package_name.__version__ == version

@pytest.mark.parametrize(("text"), [None])
def test_loop(text: str) -> None:
    return None
