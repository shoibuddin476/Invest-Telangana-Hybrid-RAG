"""Tests for input validation (no API key needed)."""
import pytest

from rag.config import SETTINGS
from rag.exceptions import InvalidQueryError
from rag.rag_chain import validate_question


def test_valid_question_is_stripped():
    assert validate_question("  What is the investment?  ") == "What is the investment?"


def test_empty_question_rejected():
    with pytest.raises(InvalidQueryError):
        validate_question("   ")


def test_too_long_question_rejected():
    with pytest.raises(InvalidQueryError):
        validate_question("a" * (SETTINGS.max_question_length + 1))


def test_control_characters_removed():
    assert validate_question("hello\x00 world") == "hello world"


def test_non_string_rejected():
    with pytest.raises(InvalidQueryError):
        validate_question(None)  # type: ignore[arg-type]