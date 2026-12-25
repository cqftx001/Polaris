from __future__ import annotations

import zipfile
from io import BytesIO

import pytest

from polaris.rag import parsing
from polaris.rag.parsing import DocumentError, Format, Parsed, UnusableDocument, detect, parse
from tests.files import MARKDOWN, pdf, rezip, slides


def outline(parsed: Parsed) -> list[tuple[tuple[str, ...], int | None, list[str]]]:
    return [(s.headings, s.page, [b.text for b in s.blocks]) for s in parsed.sections]


def reason(data: bytes, format: Format) -> DocumentError:
    with pytest.raises(UnusableDocument) as error:
        parse(data, format)
    return error.value.reason


def test_markdown() -> None:
    parsed = parse(MARKDOWN.encode(), Format.MARKDOWN)
    code = "```sql\nSELECT * FROM t WHERE id = 1;\n```"
    assert outline(parsed)[1:] == [
        (("索引",), None, ["B+树索引适合范围查询。"]),
        (("索引", "Hash 索引"), None, ["只支持等值查询，见 `getHashIndex()`。", code]),
    ]
    assert [block.whole for block in parsed.sections[2].blocks] == [False, True]


def test_markdown_headings_are_only_real_ones() -> None:
    text = (
        "\ufeff---\ntitle: x\n---\n\n### Deep\n\n```\n# comment\n```\n\n> # quoted\n\n"
        "Two\r\n===\r\n\r\n| a | b |\n|---|---|\n| 1 | 2 |\n\n## Three ##\n\nend"
    )
    parsed = parse(text.encode(), Format.MARKDOWN)
    assert outline(parsed) == [
        ((), None, ["title: x"]),
        (("Deep",), None, ["```\n# comment\n```", "> # quoted"]),
        (("Two",), None, ["| a | b |\n|---|---|\n| 1 | 2 |"]),
        (("Two", "Three"), None, ["end"]),
    ]
    table = parsed.sections[2].blocks[0]
    assert (table.whole, table.header) == (True, "| a | b |\n|---|---|")


def test_embedded_pictures_are_left_out() -> None:
    text = f"![x](data:image/png;base64,{'QUJD' * 1000}) after"
    [(_, _, [block])] = outline(parse(text.encode(), Format.MARKDOWN))
    assert block == "![x](data:image/png;base64,...) after"


def test_pdf() -> None:
    data = pdf(
        ["第一章 索引", "范围查询要用的数据结构是一棵树，它的叶子节", "点按顺序链接。", "End."],
        [],
        ["第三页的内容"],
        ["第四页的内容"],
        outline=[("一", 0, 0), ("1.1", 1, 2), ("1.2", 1, 2)],
    )
    parsed = parse(data, Format.PDF)
    assert parsed.pages == 4
    assert outline(parsed) == [
        (
            ("一",),
            1,
            ["第一章 索引\n范围查询要用的数据结构是一棵树，它的叶子节点按顺序链接。\nEnd."],
        ),
        (("一", "1.1"), 3, ["第三页的内容"]),
        (("一", "1.2"), 4, ["第四页的内容"]),
    ]


def test_pptx() -> None:
    parsed = parse(slides(), Format.PPTX)
    assert parsed.pages == 3
    assert outline(parsed) == [
        (("事务",), 1, ["隔离级别\n  可重复读", "讲一下幻读"]),
        (("对比",), 2, ["| 引擎 | 锁 |\n| --- | --- |\n| InnoDB | 行\\|锁 |", "组合里的文字"]),
        (("谢谢",), 3, []),
    ]


def test_unusable_files() -> None:
    deck = slides()
    assert reason(pdf(["secret"], password="pw"), Format.PDF) is DocumentError.ENCRYPTED
    assert reason(pdf(["x"])[:200], Format.PDF) is DocumentError.BROKEN
    assert reason(pdf([], []), Format.PDF) is DocumentError.NO_TEXT  # as a scan
    assert reason(deck[:2000], Format.PPTX) is DocumentError.BROKEN
    assert reason(rezip(deck, {"ppt/presentation.xml": b"<"}), Format.PPTX) is DocumentError.BROKEN
    assert reason(b" \n\n", Format.MARKDOWN) is DocumentError.NO_TEXT
    assert reason("中文".encode("gbk"), Format.MARKDOWN) is DocumentError.UNSUPPORTED


def test_zip_bombs() -> None:
    deck = slides()
    for name, size in (("ppt/slides/slide1.xml", 11), ("ppt/media/a.png", 201)):
        bomb = rezip(deck, {name: b" " * (size * 1024 * 1024)})
        assert len(bomb) < 1024 * 1024
        assert reason(bomb, Format.PPTX) is DocumentError.TOO_LARGE
    # Lying about the size does not help.
    bomb = rezip(deck, {"ppt/slides/slide1.xml": b" " * 11 * 1024 * 1024})
    real = (11 * 1024 * 1024).to_bytes(4, "little")
    assert bomb.count(real) == 2
    assert reason(bomb.replace(real, (99).to_bytes(4, "little")), Format.PPTX) in (
        DocumentError.BROKEN,
        DocumentError.TOO_LARGE,
    )


def test_external_entities_are_not_read(tmp_path: object) -> None:
    secret = f"{tmp_path}/secret"
    with open(secret, "w") as file:
        file.write("tell-nobody")
    deck = slides()
    xml = zipfile.ZipFile(BytesIO(deck)).read("ppt/slides/slide1.xml").decode()
    head, _, body = xml.partition("?>")
    entity = f'{head}?><!DOCTYPE x [<!ENTITY e SYSTEM "file://{secret}">]>'
    changed = entity + body.replace("隔离级别", "before &e; after")
    try:
        parsed = parse(rezip(deck, {"ppt/slides/slide1.xml": changed.encode()}), Format.PPTX)
    except UnusableDocument:
        return
    assert "before" in str(outline(parsed))
    assert "tell-nobody" not in str(outline(parsed))


def test_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parsing, "MAX_PAGES", 2)
    assert reason(pdf(["a"], ["b"], ["c"]), Format.PDF) is DocumentError.TOO_LARGE
    assert reason(slides(), Format.PPTX) is DocumentError.TOO_LARGE
    monkeypatch.setattr(parsing, "MAX_PAGES", 9)
    monkeypatch.setattr(parsing, "MAX_TEXT_CHARS", 10)
    assert reason(pdf(["12345"], ["123456"]), Format.PDF) is DocumentError.TOO_LARGE
    assert reason(slides(), Format.PPTX) is DocumentError.TOO_LARGE
    assert reason(b"12345678901", Format.MARKDOWN) is DocumentError.TOO_LARGE


@pytest.mark.parametrize(
    ("name", "data", "expected"),
    [
        ("a.MD", b"x", Format.MARKDOWN),
        ("a.txt", b"x", Format.MARKDOWN),
        ("wrong.md", b"\n%PDF-1.7", Format.PDF),
        ("a.pptx", b"PK\x03\x04", Format.PPTX),
        ("a.docx", b"PK\x03\x04", DocumentError.UNSUPPORTED),
        ("a.pptx", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", DocumentError.ENCRYPTED),
        ("a.ppt", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", DocumentError.UNSUPPORTED),
        ("a.png", b"x", DocumentError.UNSUPPORTED),
        ("a.md", b"", DocumentError.EMPTY),
    ],
)
def test_detect(name: str, data: bytes, expected: Format | DocumentError) -> None:
    if isinstance(expected, Format):
        assert detect(name, data) is expected
    else:
        with pytest.raises(UnusableDocument) as error:
            detect(name, data)
        assert error.value.reason is expected


def test_every_problem_has_a_message() -> None:
    assert set(parsing.MESSAGES) == set(DocumentError)
