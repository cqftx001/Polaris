"""Short texts from people, models and mail."""

from __future__ import annotations

import unicodedata

from agenda_mcp.errors import NotApplied

MAX_TITLE_CHARS = 200
MAX_LOCATION_CHARS = 500


def one_line(text: str) -> str:
    """Without invisible characters. PostgreSQL could not store some of them."""
    text = " ".join(text.split())
    kept = (char for char in text if unicodedata.category(char) not in {"Cc", "Cf", "Cs"})
    return unicodedata.normalize("NFC", " ".join("".join(kept).split()))


def clean(text: str, limit: int, what: str) -> str:
    text = one_line(text)
    if len(text) > limit:
        raise NotApplied("INVALID_ARGUMENTS", f"The {what} has more than {limit} characters.")
    return text


def clean_title(title: str) -> str:
    title = clean(title, MAX_TITLE_CHARS, "title")
    if not title:
        raise NotApplied("INVALID_ARGUMENTS", "The title is empty.")
    return title


def title_key(text: str) -> str:
    """The same whatever the case, the width or the spaces."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(unicodedata.normalize("NFKC", folded).split())
