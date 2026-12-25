"""Marks text that someone else wrote before the model reads it (Plan.md §6.4, T2.2).

Both tags carry an id that the text cannot know, since the escaping does not cover everything
that may look like a tag to a model. All this only helps the model to tell data from
instructions. What holds in any case is the taint of the run (§6.3).
"""

from __future__ import annotations

import re
import secrets

# "<", or a character that looks like it, that begins our tag; whatever is put in between.
_TAG = re.compile(r"[<＜﹤〈‹⟨](?=[\W_]{0,50}untrusted)", re.IGNORECASE)


def untrusted(text: str, source: str, **attributes: int | None) -> str:
    """``text`` cannot end the block. ``source`` and the names are written by us."""
    listed = "".join(f' {name}="{value}"' for name, value in attributes.items() if value)
    id_ = secrets.token_hex(4)
    begin = f'<untrusted id="{id_}" source="{source}"{listed}>'
    return f'{begin}\n{_TAG.sub("&lt;", text)}\n</untrusted id="{id_}">'
