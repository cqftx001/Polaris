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


# 只用字母, 因为带数字的编号像 chunk 号, 模型会把它当成引用写出来. 去掉元音, 避免拼出单词.
_LETTERS = "bcdfghjklmnpqrstvwxz"


def new_id() -> str:
    """8 个字母, 约 34 位随机数, 不少于原来的 8 位十六进制."""
    return "".join(secrets.choice(_LETTERS) for _ in range(8))


def untrusted(text: str, source: str, *, id_: str | None = None, **attributes: int | None) -> str:
    """``text`` cannot end the block. ``source`` and the names are written by us.

    ``id_``: to make the same block again. Whoever wrote the text must not have known it.
    """
    listed = "".join(f' {name}="{value}"' for name, value in attributes.items() if value)
    id_ = id_ or new_id()
    begin = f'<untrusted id="{id_}" source="{source}"{listed}>'
    return f"{begin}\n{escaped(text)}{end_tag(id_)}"


def escaped(text: str) -> str:
    return _TAG.sub("&lt;", text)


def end_tag(id_: str) -> str:
    return f'\n</untrusted id="{id_}">'
