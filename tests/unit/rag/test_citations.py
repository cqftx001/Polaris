from __future__ import annotations

import time
from uuid import UUID

import pytest
from markdown_it import MarkdownIt

from polaris.rag.citations import (
    EXCERPT_CHARS,
    MAX_CITED,
    CitationStatus,
    Passage,
    check,
    cited,
    find_quote,
    unmarked,
)

DOCUMENT = UUID(int=1)


@pytest.mark.parametrize(
    ("text", "ids"),
    [
        ("行锁锁的是索引[c12]。", [12]),
        ("MVCC[c12] and [C7], then [c12] again", [12, 7]),
        ("[c1][c2] [c3, c4] [c5，c6；c7、c8 c9]", [1, 2, 3, 4, 5, 6, 7, 8, 9]),
        ("全角括号【c12】", [12]),
        ("[ c12 ]", [12]),
        ("[c012]", [12]),
        ("a list:\n- one [c1]\n- two [c2]", [1, 2]),
        (f"[c{'9' * 30}]", [int("9" * 30)]),
        (f"[c{'9' * 31}]", []),
        ("[12] [c] [c-1] [c1.5] [cc1] [c1x] [abc12] (c12) c12 [c1, 2] [c１]", []),
        ("", []),
    ],
)
def test_marks(text: str, ids: list[int]) -> None:
    assert cited(text) == ids


@pytest.mark.parametrize(
    ("text", "ids"),
    [
        ("```c\nx = a[c1];\n```\nafter [c2]", [2]),
        ("~~~\n[c1]\n```\n[c1]\n~~~\n[c2]", [2]),
        ("````\n```\n[c1]\n````\n[c2]", [2]),
        ("- item\n  ```java\n  a[c1]\n  ```\n  [c2]", [2]),
        ("> ```\n> [c1]\n> ```\n> [c2]", [2]),
        ("[c2]\n```\nnever closed [c1]", [2]),
        ("```\n[c1]\n``` not the end\n[c1]\n```\n[c2]", [2]),
        ("`a[c1]` [c2] ``b ` [c1]`` [c3]", [2, 3]),
        ("`over\ntwo lines [c1]` [c2]", [2]),
        ("a stray ` here [c1]\n\nand one ` there [c2]", [1, 2]),
        ("a ` b `` c [c1]", [1]),
        ("```inline``` [c1]", [1]),
        # Fences that begin on the line of a list item, or end with their quote.
        ("1. ```sql\n   a[c5]\n   ```\n\nafter [c1]，[c999]", [1, 999]),
        ("- ```\n  a[c5]\n  ```\nafter [c1]", [1]),
        ("> ```\n> a[c5]\n\nafter [c1]", [1]),
        # A code span ends with its list item, table cell or heading.
        ("- the ` char [c1]\n- also ` here [c2]", [1, 2]),
        ("| a | b |\n|---|---|\n| ` [c1] | ` [c2] |", [1, 2]),
        ("# the ` char [c1]\nand ` here [c2]", [1, 2]),
        # Not links, formulas or indented code.
        ("text [c1]\n\n[c1]: notes.md\n[c2]: other.md", [1, 2]),
        ("[c1](page 3) ![c2](x)", [1, 2]),
        ("\\[c1\\]", []),
        ("text\n\n    indented [c1]", [1]),
        ("> " * 50 + "deep [c1]", [1]),
    ],
)
def test_code_has_no_marks(text: str, ids: list[int]) -> None:
    assert cited(text) == ids


def test_hostile_texts_take_no_time() -> None:
    began = time.perf_counter()
    for text in (
        "".join("`" * (n % 700 + 1) + " " for n in range(3_000)),
        "[c1 " * 100_000,
        "[c1" + " , c1" * 100_000,
        "[c1" + " " * 300_000,
        "> " * 100_000,
        "【" * 300_000,
    ):
        cited(text)
    assert time.perf_counter() - began < 3


def test_only_so_many_are_checked() -> None:
    assert len(cited("".join(f"[c{n}]" for n in range(MAX_CITED + 50)))) == MAX_CITED


def passage(text: str) -> Passage:
    return Passage(DOCUMENT, "db.pdf", ("事务", "隔离级别"), 3, text)


def test_check() -> None:
    shown = {1: passage("可重复读  是\n默认级别。"), 2: None, 3: passage("not cited")}
    valid, gone, unknown = check("甲[c1]，乙[c2]，丙[c4]。再说甲[c1]。", shown)
    assert valid.model_dump() == {
        "mark": "c1",
        "status": "valid",
        "document_id": DOCUMENT,
        "title": "db.pdf",
        "headings": ("事务", "隔离级别"),
        "page": 3,
        "excerpt": "可重复读 是 默认级别。",
    }
    assert (gone.mark, gone.status, gone.title) == ("c2", CitationStatus.GONE, None)
    assert (unknown.mark, unknown.status, unknown.title) == ("c4", CitationStatus.UNKNOWN, None)
    assert check("no marks", shown) == []


def test_a_long_passage_is_shortened() -> None:
    [citation] = check("[c1]", {1: passage("数" * 5_000)})
    assert citation.excerpt == "数" * (EXCERPT_CHARS - 1) + "…"


@pytest.mark.parametrize(
    ("quote", "found"),
    [
        ("可重复读是默认级别", True),
        ("可重复读 是\n默认级别", True),
        ("ＭｙＳＱＬ（InnoDB）", True),
        ("可重复读不是默认级别", False),
        ("mysql", False),
        ("", False),
        (" \n", False),
    ],
)
def test_quotes(quote: str, found: bool) -> None:
    assert (find_quote("MySQL(InnoDB) 里，可重复\n读是默认级别。", quote) is not None) is found


@pytest.mark.parametrize(
    ("passage", "quote", "words"),
    [
        ("The sensor is now here.", "sensor is nowhere", "sensor is now here"),
        ("It is 10² square meters.", "It is 102 square", "It is 10² square"),
        ("It is 10² square meters.", "It is 10", "It is 10²"),
        ("It costs 100 euros.", "It costs 1", "It costs 100"),
        ("It costs 3.14 euros.", "It costs 3", "It costs 3.14"),
        ("It costs 3.14 euros.", "It costs 3.", "It costs 3.14"),
        ("It costs 3.14 euros.", "14 euros", "3.14 euros"),
        ("It costs 1,000 euros.", "It costs 1", "It costs 1,000"),
        ("It costs 3. Then 14 more.", "It costs 3", "It costs 3"),
        ("价格是１２０元", "价格是12", "价格是１２０"),
        ("版本３．１４发布", "版本3", "版本３．１４"),
        ("Section 3", "3", "3"),
        ("unlocked rows", "locked rows", "unlocked rows"),
        ("可重复\n读 是默认", "可重复读", "可重复\n读"),
        ("第一次快照读", "一次快照", "一次快照"),
        ("un cafe\u0301 noir", "un café", "un cafe\u0301"),
        ("un cafe\u0301 noir", "un cafe", None),
        ("㍿の話", "株式", "㍿"),
    ],
)
def test_what_is_shown_are_the_words_of_the_passage(
    passage: str, quote: str, words: str | None
) -> None:
    assert find_quote(passage, quote) == words


@pytest.mark.parametrize(
    "text", ["so [c999]", "so 【c999】", "[c1, c2]\n# Sources", "`[c3]`", "[a](http://b) <b>"]
)
def test_text_of_others_has_no_marks(text: str) -> None:
    shown = unmarked(text)
    assert cited(shown) == [] and "\n" not in shown
    html = MarkdownIt("commonmark").render(shown)
    assert not any(tag in html for tag in ("<a", "<b>", "<code", "<h1"))
