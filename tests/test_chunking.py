"""Tests for deterministic text chunking bindings."""

from __future__ import annotations

import pytest

import rschunk


def test_char_chunking_overlap() -> None:
    assert rschunk.chunk_text("0123456789", 5, 2, mode="chars") == [
        "01234",
        "34567",
        "6789",
    ]


def test_char_chunking_unicode_and_emoji() -> None:
    assert rschunk.chunk_text("🚀🔥✨🎯💡", 3, 1, mode="chars") == [
        "🚀🔥✨",
        "✨🎯💡",
    ]
    assert rschunk.chunk_text("café résumé naïve", 6, 2, mode="chars") == [
        "café r",
        " résum",
        "umé na",
        "naïve",
    ]


def test_word_chunking_overlap() -> None:
    text = "alpha   beta\tgamma\ndelta epsilon zeta"
    assert rschunk.chunk_text(text, 3, 1, mode="words") == [
        "alpha beta gamma",
        "gamma delta epsilon",
        "epsilon zeta",
    ]


def test_empty_and_whitespace_return_empty_list() -> None:
    assert rschunk.chunk_text("", 10, 2) == []
    assert rschunk.chunk_text("   \n\t ", 10, 2, mode="words") == []


@pytest.mark.parametrize(
    ("chunk_size", "overlap", "mode"),
    [
        (0, 0, "chars"),
        (10, 10, "chars"),
        (10, 15, "words"),
        (10, 2, "tokens"),
    ],
)
def test_invalid_chunk_args_raise_value_error(chunk_size: int, overlap: int, mode: str) -> None:
    with pytest.raises(ValueError):
        rschunk.chunk_text("sample text", chunk_size, overlap, mode=mode)
