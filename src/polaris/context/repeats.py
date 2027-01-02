"""Passages that a run has been given already.

Searches with similar words find the same passages, and all results are sent again at each step.
So a passage that an earlier result of the same run still shows in full is only named. This is
decided anew each time that the context is put together, from what is in it: once the earlier
result was cleared or summarized, the next one shows the passage in full. What is stored stays
whole, so citations and ``read_tool_result`` do not depend on it.
"""

from __future__ import annotations

import re

NOTE = "[The same text as for this chunk in an earlier result above.]"

# As the search tool writes them. The text of a document cannot contain such a tag, as it is
# escaped, and does not know the id.
_PASSAGE = re.compile(
    r'(?P<begin><untrusted id="(?P<id>[0-9a-z]+)" source="document" chunk="(?P<chunk>[0-9]+)"'
    r"[^>\n]*>"
    r"\nDocument: [^\n]*\n(?:Section: [^\n]*\n)?\n)"
    r'(?P<text>.*?)(?P<end>\n</untrusted id="(?P=id)">)',
    re.DOTALL,
)


def without_repeats(content: str, seen: set[tuple[str, str]]) -> str:
    """``seen``: the passages (chunk, text) of the results before this one. Those that this one
    shows are added."""

    def shown(passage: re.Match[str]) -> str:
        key = passage["chunk"], passage["text"]
        if key in seen and len(passage["text"]) > len(NOTE):
            return f"{passage['begin']}{NOTE}{passage['end']}"
        seen.add(key)
        return passage[0]

    return _PASSAGE.sub(shown, content)
