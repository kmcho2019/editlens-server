"""Expected values from EditLens 05a588f, scripts/preprocess.py."""

import pytest

from editlens.preprocess import clean_text, count_words


@pytest.mark.parametrize(
    ("text", "expected", "words"),
    [
        ("   \t\n  ", "", 0),
        ("Thoughts</think>  A\tB\n</think>ignored", "a b", 6),
        ("\n**Surely**\n\n Hello ✨ World!\n", "hello :sparkles: world!", 3),
        (
            "😊 Here you go\nText",
            ":smiling_face_with_smiling_eyes: here you go text",
            4,
        ),
        ("Sure\n", "sure", 1),
        ("here is\nmore", "here is more", 3),
        (
            "Thoughts</think>  ## Abstract::\nIt's 👩‍🔬!\n\nA\u00a0B",
            "it's :woman_scientist:! a b",
            7,
        ),
        (
            "## I'm happy to help\n A_B élan 한글 2.5 😃",
            "a_b élan 한글 2.5 :grinning_face_with_big_eyes:",
            10,
        ),
        ("Title: Demo\nONE\nTWO", "one two", 4),
        ("Certainly\nOnly\r\nBody", "only body", 3),
        ("Café_123 can't foo-bar 한국어", "café_123 can't foo-bar 한국어", 6),
    ],
)
def test_upstream(text: str, expected: str, words: int) -> None:
    assert clean_text(text) == expected
    assert count_words(text) == words
