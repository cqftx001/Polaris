"""Titles are how people and models name an item, so small differences must not matter."""

from __future__ import annotations

import unicodedata

from study_mcp.errors import NotApplied

MAX_TITLE_CHARS = 200
MAX_SOURCE_CHARS = 500
_MAX_KEY_CHARS = 400  # folding can make a title longer, and an index entry has a limit


def clean(text: str, limit: int, what: str) -> str:
    """One line without invisible characters. PostgreSQL could not store some of them."""
    text = " ".join(text.split())
    kept = (char for char in text if unicodedata.category(char) not in {"Cc", "Cf", "Cs"})
    text = " ".join("".join(kept).split())
    if len(text) > limit:
        raise NotApplied("INVALID_ARGUMENTS", f"The {what} has more than {limit} characters.")
    return text


def clean_title(title: str) -> str:
    title = unicodedata.normalize("NFC", clean(title, MAX_TITLE_CHARS, "title"))
    if not title:
        raise NotApplied("INVALID_ARGUMENTS", "The title is empty.")
    return title


def title_key(title: str) -> str:
    """The same whatever the case, the width or the spaces. ``title`` is a clean one."""
    folded = unicodedata.normalize("NFKC", title).casefold()
    key = " ".join(unicodedata.normalize("NFKC", folded).split())
    if len(key) > _MAX_KEY_CHARS:
        raise NotApplied("INVALID_ARGUMENTS", "The title is too long.")
    return key
