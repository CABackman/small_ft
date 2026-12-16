"""Test suite for molecule atom counter validator"""

import pytest

from llm_posttrain import validate_output


@pytest.mark.parametrize(
    ("sim_output", "smiles", "expected_response"),
    [
        ('{"C": 1}', "C", True),
        ('{"C": 15}', "C", False),
        ('{"O": 1}', "O", True),
        ('{"H": 2}', "H2", False),
        ('{"C": 9, "O": 4}', "CC(=O)Oc1ccccc1C(=O)O", True),
        ('{"C": 99, "O": 4}', "CC(=O)Oc1ccccc1C(=O)O", False),
    ],
    ids=[
        "base case",
        "wrong case",
        "water",
        "no heavy, wrong",
        "aspirin",
        "aspirin, wrong",
    ],
)
def test_validator(smiles: str, sim_output: str, expected_response: bool) -> None:
    assert validate_output(sim_output, smiles) is expected_response
