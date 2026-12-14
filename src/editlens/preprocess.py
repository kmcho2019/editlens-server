"""Adapted from Pangram Labs EditLens scripts/preprocess.py (CC BY-NC-SA 4.0)."""

import re

import emoji

HEADERS = ("Sure", "Here", "Abstract", "Title", "I'm happy to help", "Certainly")


def clean_text(text: str) -> str:
    text = emoji.demojize(text)
    if "</think>" in text:
        # Upstream keeps only the segment between the first two closing tags.
        text = text.split("</think>")[1].strip()
    paragraphs = [line for line in text.split("\n") if line.strip()]
    if len(paragraphs) > 1:
        first = re.sub(r"^[^a-zA-Z0-9]*", "", paragraphs[0])
        if emoji.replace_emoji(first, "").startswith(HEADERS):
            text = "\n".join(paragraphs[1:])
    return re.sub(r"\s+", " ", text.lower()).strip()


def count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))
