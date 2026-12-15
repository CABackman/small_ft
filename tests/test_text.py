import pytest

from py_template.text import slugify


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello World", "hello-world"),
        ("  Spaces   everywhere  ", "spaces-everywhere"),
        ("C'est déjà l'été!", "cest-deja-lete"),
        ("a--b__c", "a-b-c"),
        ("", ""),
        ("a - b", "a-b"),
        ("hello!!world", "hello-world"),
    ],
    ids=[
        "basic",
        "spaces",
        "accents",
        "separators",
        "empty",
        "mixed space -",
        "double !!",
    ],
)
def test_slugify_examples(text: str, expected: str) -> None:
    assert slugify(text) == expected


@pytest.mark.parametrize(
    ("text"), ["spaces", "one-two", ""], ids=["word", "dash", "empty"]
)
def test_already_correct(text: str) -> None:
    assert slugify(text) == text


@pytest.mark.parametrize(("text", "answer"), [("!!!", "")], ids=["!"])
def test_explain(text: str, answer: str) -> None:
    assert slugify(text) == answer
