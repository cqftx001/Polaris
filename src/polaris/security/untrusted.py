"""Marks text that someone else wrote before the model reads it (Plan.md §6.4, T2.2).

This only helps the model to tell data from instructions. What holds in any case is the taint
of the run (§6.3).
"""

from __future__ import annotations

import re

# "<", or a character that looks like it, that begins our tag; whatever is put in between.
_TAG = re.compile(r"[<＜﹤〈‹⟨](?=[\W_]{0,50}untrusted)", re.IGNORECASE)


def untrusted(text: str, source: str, **attributes: int | None) -> str:
    """``text`` cannot end the block. ``source`` and the names are written by us."""
    listed = "".join(f' {name}="{value}"' for name, value in attributes.items() if value)
    return f'<untrusted source="{source}"{listed}>\n{_TAG.sub("&lt;", text)}\n</untrusted>'
