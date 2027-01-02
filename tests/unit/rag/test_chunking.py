from __future__ import annotations

import pytest

from polaris.context.tokens import estimate_tokens
from polaris.rag import chunking
from polaris.rag.chunking import HARD_MAX_CHARS, MAX_CHARS, OVERLAP_CHARS, split
from polaris.rag.parsing import Block, DocumentError, Section, UnusableDocument


def one(*blocks: Block) -> list[str]:
    return [chunk.text for chunk in split([Section(("H",), 7, list(blocks))])]


def squeeze(text: str) -> str:
    return "".join(text.split())


def test_small_blocks_share_a_chunk_but_sections_do_not() -> None:
    sections = [
        Section(("A",), 1, [Block("one"), Block("two\n- three")]),
        Section(("A", "B"), 2, [Block("four")]),
    ]
    found = split(sections)
    assert [(c.text, c.headings, c.page) for c in found] == [
        ("one\n\ntwo\n- three", ("A",), 1),
        ("four", ("A", "B"), 2),
    ]
    assert found[1].search_text == "A > B\nfour"
    assert split(sections) == found


def test_long_text_is_divided_between_sentences_and_overlaps() -> None:
    sentences = [f"第{i}句话讲的是数据库索引的第{i}个性质，内容并不重要。" for i in range(200)]
    text = "".join(sentences)
    parts = one(Block(text))
    assert len(parts) > 4
    end = 0
    for part in parts:
        assert len(part) <= MAX_CHARS
        assert part.endswith("。")
        assert part.startswith("第")
        start = text.index(part)
        assert start <= end  # nothing is left out
        assert end == 0 or 0 < end - start <= OVERLAP_CHARS
        end = start + len(part)
    assert end == len(text)


def test_text_without_sentences_is_cut() -> None:
    text = "字" * (2 * MAX_CHARS + 1)
    parts = one(Block(text))
    assert [len(part) for part in parts] == [MAX_CHARS, MAX_CHARS, 1]


def test_code_and_tables_stay_whole() -> None:
    code = "```\n" + "x = 1\n" * 400 + "```"
    assert MAX_CHARS < len(code) < HARD_MAX_CHARS
    text = "Before. " * 100
    assert one(Block(text), Block(code, whole=True), Block("after")) == [
        text.strip(),
        code,
        "after",
    ]


def test_a_huge_table_repeats_its_header() -> None:
    header = "| a | b |\n|---|---|"
    rows = [f"| {i} | {'v' * 50} |" for i in range(300)]
    parts = one(Block("\n".join([header, *rows]), whole=True, header=header))
    assert len(parts) > 3
    assert all(part.startswith(header + "\n| ") and len(part) <= HARD_MAX_CHARS for part in parts)
    assert [row for part in parts for row in part.splitlines()[2:]] == rows


def test_nothing_is_lost_in_a_mixture() -> None:
    blocks = [Block(f"B{i}. " + f"word{i} " * (i * 37 % 300), whole=i % 5 == 0) for i in range(40)]
    joined = squeeze("".join(one(*blocks)))
    for block in blocks:
        for word in block.text.split():
            assert word in joined


def test_a_heading_alone_is_found_unless_it_only_introduces_others() -> None:
    sections = [Section(()), Section(("A",)), Section(("A", "B")), Section(("C",), 3)]
    found = split(sections)
    assert [(c.text, c.search_text) for c in found] == [("B", "A > B\nB"), ("C", "C")]


def test_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chunking, "MAX_CHUNKS", 2)
    with pytest.raises(UnusableDocument) as error:
        split([Section(("A",), i, [Block("x")]) for i in range(3)])
    assert error.value.reason is DocumentError.TOO_LARGE


def test_token_estimate() -> None:
    assert estimate_tokens("数据库") == 3
    assert estimate_tokens("index of words") == 5
    assert estimate_tokens("a=1;") == 4
    assert estimate_tokens("") == 0
