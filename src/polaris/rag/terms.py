"""Search terms of mixed Chinese and English text (Plan.md §3, T2.1).

The index and the queries (T2.2) must use the same terms, so both call ``terms``. Documents
have to be read in again after a change here.

Not for the event loop: the first call loads jieba's dictionary, which takes about a second,
and a long text also takes a while.
"""

from __future__ import annotations

import re
import unicodedata
import warnings
from functools import cache
from typing import Any

MAX_TERM_CHARS = 64
_MAX_POSITION = 16383  # of a tsvector; it keeps at most 256 per term
_MAX_POSITIONS = 256
_MAX_QUERY_TERMS = 100

# Only for queries, so that a change here does not affect stored documents.
_CHINESE_STOP_WORDS = frozenset(
    word
    for line in (
        "的 了 和 是 在 有 与 及 或 也 都 就 而 但 被 把 对 从 到 向 于 以 为 之 其 这 那",
        "这个 那个 这些 那些 我 你 他 她 它 我们 你们 他们 吗 呢 吧 啊 着 过 地 得 很 最",
        "请 请问 什么 怎么 怎样 如何 为什么 哪些 哪个 哪 谁 一个 一下 是否 有没有 没有 不",
        "会 能 可以 要 介绍 说明",
    )
    for word in line.split()
)
_ENGLISH_STOP_WORDS = frozenset(
    word
    for line in (
        "a an the and or of in on at to for from by with as is are was were be been do does did",
        "can could should would will how what why when where which who whom this that these those",
        "it its i me my we our you your he she they them their not no if than then there about",
        "into s t",
    )
    for word in line.split()
)

_HAN = "\u3400-\u9fff\uf900-\ufaff\U00020000-\U0003ffff"
# Chinese text, a name with a version, a version, or a word: also identifiers, C++ and C#.
_PIECE = re.compile(rf"[{_HAN}]+|[^\W\d{_HAN}]+\d+(?:\.\d+)+|\d+(?:\.\d+)+|[^\W{_HAN}]+[+#]*")
_HAN_ONLY = re.compile(rf"[{_HAN}]+")
_NAME_AND_VERSION = re.compile(r"((\D+)\d+)\.[\d.]+")
_NAME_AND_NUMBER = re.compile(r"([A-Za-z]{2,})(\d+)")
_IO = re.compile(r"(?<![A-Za-z0-9_/])I/O(?![A-Za-z0-9_/])", re.IGNORECASE)
_WORD_PART = re.compile(r"[A-Z]+(?![a-z])\d*|[A-Z]?[a-z]+\d*|\d+")


def terms(text: str) -> list[str]:
    """In order. A compound such as ``maxTokens`` is followed by its parts."""
    found: list[str] = []
    for piece in _PIECE.findall(_IO.sub("IO", unicodedata.normalize("NFKC", text))):
        if _HAN_ONLY.fullmatch(piece):
            words = list(_jieba().cut_for_search(piece))
            found += words
            # It guesses words that are not in its dictionary, such as 用行锁. Without the
            # guess these are single characters, so 行锁 is found in there as well.
            found += [w for w in _jieba().cut_for_search(piece, HMM=False) if w not in words]
            continue
        if named := _NAME_AND_VERSION.fullmatch(piece):  # Python3.12
            version = piece[len(named[2]) :]
            major = version.split(".")[0]
            both = (piece, named[1], named[2], major, version)
            found += [term[:MAX_TERM_CHARS].lower() for term in both]
            continue
        word = piece[:MAX_TERM_CHARS]
        found.append(word.lower())
        if len(piece) <= MAX_TERM_CHARS and "." not in piece:
            parts = [part.lower() for part in _WORD_PART.findall(word)]
            if numbered := _NAME_AND_NUMBER.fullmatch(word):  # Java8, also written Java 8
                parts = [numbered[1].lower(), numbered[2]]
            if parts != [word.lower()] and word.isascii():
                found += parts
    return found


def query_terms(text: str) -> list[str]:
    """Each term once, without words that are in every text, unless there are no others.

    In a Chinese question English words are what it is about: ``is 和 == 的区别``.
    """
    found = list(dict.fromkeys(terms(text)))
    common = _CHINESE_STOP_WORDS if re.search(f"[{_HAN}]", text) else _ENGLISH_STOP_WORDS
    telling = [term for term in found if term not in common]
    return (telling or found)[:_MAX_QUERY_TERMS]


def tsquery(found: list[str]) -> str:
    """Any of the terms, as PostgreSQL's text form of a tsquery. Not for an empty list."""
    return " | ".join(map(_quote, found))


def tsvector(found: list[str]) -> str:
    """The terms as PostgreSQL's text form of a tsvector.

    Its own parser would split them again, by rules that do not suit code.
    """
    positions: dict[str, list[int]] = {}
    for position, term in enumerate(found, 1):
        at = positions.setdefault(term, [])
        if len(at) < _MAX_POSITIONS and (not at or position <= _MAX_POSITION):
            at.append(min(position, _MAX_POSITION))
    return " ".join(f"{_quote(term)}:{','.join(map(str, at))}" for term, at in positions.items())


def _quote(term: str) -> str:
    """Within quotes nothing is an operator."""
    return "'{}'".format(term.replace("\\", "\\\\").replace("'", "''"))


@cache
def _jieba() -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # invalid escapes in its source
        import jieba
    tokenizer = jieba.Tokenizer()
    # ``initialize`` would keep a copy of the dictionary in the shared temporary directory
    # and load it with ``marshal``, whoever wrote it.
    tokenizer.FREQ, tokenizer.total = tokenizer.gen_pfdict(tokenizer.get_dict_file())
    tokenizer.initialized = True
    return tokenizer
