from __future__ import annotations

import contextlib
import tracemalloc
import zipfile
import zlib
from io import BytesIO

import pytest

from polaris.rag import parsing
from polaris.rag.parsing import DocumentError, Format, Parsed, UnusableDocument, detect, parse
from tests.files import MARKDOWN, pdf, rezip, slides

SLIDE = "ppt/slides/slide1.xml"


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


def test_what_a_reader_does_not_see_is_left_out() -> None:
    text = (
        '# One\n\ntext\n\n---\n\n<a id="x"></a><!-- topic: x -->\n<a id="y"></a>\n\n'
        "<!-- a -> b\n\ncomment -->\n\n</details>\n\n# Two\n\n<!-- c --> seen\n\n<b>bold</b>\n\n"
        "<details><summary>More</summary>\n\n![](a.png)\n\n`<a>`\n\n```\n---\n```\n"
    )
    parsed = parse(text.encode(), Format.MARKDOWN)
    assert outline(parsed) == [
        ((), None, []),
        (("One",), None, ["text"]),
        (
            ("Two",),
            None,
            [
                "<!-- c --> seen",
                "<b>bold</b>",
                "<details><summary>More</summary>",
                "![](a.png)",
                "`<a>`",
                "```\n---\n```",
            ],
        ),
    ]
    assert reason(b"<!-- only this -->\n", Format.MARKDOWN) is DocumentError.NO_TEXT


def test_tags_that_a_reader_may_want_are_kept() -> None:
    for block in ['<beans>\n  <bean id="ds" class="DataSource"/>\n</beans>', '<img alt="架构图">']:
        [(_, _, blocks)] = outline(parse(f"配置：\n\n{block}\n".encode(), Format.MARKDOWN))
        assert blocks == ["配置：", block]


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


def test_a_zip_bomb_is_refused() -> None:
    bomb = rezip(slides(), {SLIDE: b" " * (11 * 1024 * 1024)})
    assert len(bomb) < 1024 * 1024
    assert reason(bomb, Format.PPTX) is DocumentError.TOO_LARGE


def peak_mb(data: bytes) -> float:
    tracemalloc.start()
    try:
        with contextlib.suppress(UnusableDocument):
            parse(data, Format.PPTX)
        return tracemalloc.get_traced_memory()[1] / 1024**2
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("method", [zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_a_zip_that_lies_about_its_sizes(method: int) -> None:
    size = 60 * 1024 * 1024
    bomb = rezip(slides(), {SLIDE: b" " * size}, method)
    real, crc = size.to_bytes(4, "little"), zlib.crc32(b" " * size).to_bytes(4, "little")
    assert bomb.count(real) == bomb.count(crc) == 2
    lie = bomb.replace(real, (99).to_bytes(4, "little"))
    lie = lie.replace(crc, zlib.crc32(b" " * 99).to_bytes(4, "little"))
    assert reason(lie, Format.PPTX) is DocumentError.BROKEN
    assert peak_mb(lie) < 30


def test_media_are_not_unpacked_whatever_they_are() -> None:
    assert peak_mb(rezip(slides(), {"ppt/media/a.png": b" " * (60 * 1024 * 1024)})) < 30
    # A slide does not get around the limit by its folder.
    deck = slides()
    with zipfile.ZipFile(BytesIO(deck)) as source:
        types = source.read("[Content_Types].xml").replace(b"slides/slide1.", b"media/slide1.")
        links = source.read("ppt/_rels/presentation.xml.rels")
        slide, slide_links = source.read(SLIDE), source.read("ppt/slides/_rels/slide1.xml.rels")
    moved = rezip(
        deck,
        {
            "[Content_Types].xml": types,
            "ppt/_rels/presentation.xml.rels": links.replace(b"slides/slide1.", b"media/slide1."),
            "ppt/media/slide1.xml": slide + b" " * (60 * 1024 * 1024),
            "ppt/media/_rels/slide1.xml.rels": slide_links,
        },
    )
    assert peak_mb(moved) < 30


def test_text_with_a_formula() -> None:
    """PowerPoint wraps such a box in alternatives, for programs that do not know formulas."""
    with zipfile.ZipFile(BytesIO(slides())) as source:
        xml = source.read(SLIDE).decode()
    start = xml.index("<p:sp>", xml.index("<p:sp>") + 1)
    end = xml.index("</p:sp>", start) + len("</p:sp>")
    box = xml[start:end]
    wrapped = (
        '<mc:AlternateContent xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006">'
        f'<mc:Choice Requires="a14">{box}</mc:Choice>'
        f"<mc:Fallback>{box}</mc:Fallback></mc:AlternateContent>"
    )
    deck = rezip(slides(), {SLIDE: (xml[:start] + wrapped + xml[end:]).encode()})
    assert outline(parse(deck, Format.PPTX)) == outline(parse(slides(), Format.PPTX))


def test_lines_like_link_definitions_are_kept() -> None:
    text = "[定义]: 事务是最小单位。\n\n[^1]: 这是脚注。\n\n[a]: http://x 'y'"
    [(_, _, blocks)] = outline(parse(text.encode(), Format.MARKDOWN))
    assert "\n\n".join(blocks) == text


def test_long_headings_are_kept_in_full() -> None:
    long = "很长的一段话。" * 60
    [_, section] = parse(f"{long}\n---\n\nend".encode(), Format.MARKDOWN).sections
    assert [len(heading) for heading in section.headings] == [200]
    assert [block.text for block in section.blocks] == [long, "end"]

    with zipfile.ZipFile(BytesIO(slides())) as source:
        xml = source.read(SLIDE).decode()
    deck = rezip(slides(), {SLIDE: xml.replace("事务", long).encode()})
    assert parse(deck, Format.PPTX).sections[0].blocks[0].text == long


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
        ("a.md", "# 文件头是 %PDF-1.7".encode(), Format.MARKDOWN),
        ("a.md", b"\xef\xbb\xbf%PDF-1.7", Format.PDF),
        ("a.pdf", b"junk %PDF-1.7", Format.PDF),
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
