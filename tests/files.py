"""Small generated files to upload."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Sequence

import pptx
from pptx.util import Inches
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen.canvas import Canvas

FONT = "STSong-Light"

MARKDOWN = """# 索引

B+树索引适合范围查询。

## Hash 索引

只支持等值查询，见 `getHashIndex()`。

```sql
SELECT * FROM t WHERE id = 1;
```
"""


def pdf(
    *pages: Sequence[str], outline: Sequence[tuple[str, int, int]] = (), password: str | None = None
) -> bytes:
    """``outline``: title, level and page index."""
    pdfmetrics.registerFont(UnicodeCIDFont(FONT))
    buffer = io.BytesIO()
    canvas = Canvas(buffer, encrypt=password)
    for index, lines in enumerate(pages):
        for title, level, page in outline:
            if page == index:
                canvas.bookmarkPage(title)
                canvas.addOutlineEntry(title, title, level)
        canvas.setFont(FONT, 12)
        for row, line in enumerate(lines):
            canvas.drawString(72, 750 - 16 * row, line)
        canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def slides() -> bytes:
    deck = pptx.Presentation()
    first = deck.slides.add_slide(deck.slide_layouts[1])
    first.shapes.title.text = "事务"
    body = first.placeholders[1].text_frame
    body.text = "隔离级别"
    nested = body.add_paragraph()
    nested.text, nested.level = "可重复读", 1
    first.notes_slide.notes_text_frame.text = "讲一下幻读"

    second = deck.slides.add_slide(deck.slide_layouts[5])
    second.shapes.title.text = "对比"
    size = [Inches(1)] * 4
    table = second.shapes.add_table(2, 2, *size).table
    for i, value in enumerate(("引擎", "锁", "InnoDB", "行|锁")):
        table.cell(i // 2, i % 2).text = value
    group = second.shapes.add_group_shape()
    group.shapes.add_textbox(*size).text_frame.text = "组合里的文字"

    deck.slides.add_slide(deck.slide_layouts[5]).shapes.title.text = "谢谢"
    buffer = io.BytesIO()
    deck.save(buffer)
    return buffer.getvalue()


def rezip(data: bytes, changed: dict[str, bytes], method: int = zipfile.ZIP_DEFLATED) -> bytes:
    """The archive with these entries replaced or added."""
    buffer = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(data)) as source,
        zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as target,
    ):
        for name in source.namelist():
            if name not in changed:
                target.writestr(name, source.read(name))
        for name, content in changed.items():
            target.writestr(name, content, method)
    return buffer.getvalue()
