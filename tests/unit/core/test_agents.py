"""另一个 Agent 的答案怎么变成一次工具调用的结果."""

from __future__ import annotations

from uuid import uuid4

from polaris.core.agents import MAX_RESULT_CHARS, Report, _compose, parse_report
from polaris.rag.citations import Passage, Shown, cited
from polaris.security.untrusted import escaped


def passage(text: str, title: str = "notes.md") -> Passage:
    return Passage(uuid4(), title, ("一", "二"), None, text)


def places(data: object) -> list[Shown]:
    assert isinstance(data, dict)
    return [Shown.model_validate(chunk) for chunk in data["chunks"]]


def test_the_form_of_an_answer() -> None:
    good = parse_report('```json\n{"conclusion": " x ", "gaps": ["y"]}\n```')
    assert good == Report(conclusion="x", gaps=("y",))
    for bad in ("", "x", "[]", '{"conclusion": " "}', '{"conclusion": "' + "x" * 2401 + '"}'):
        assert isinstance(parse_report(bad), str)


def test_what_is_stored_can_be_stored() -> None:
    found = parse_report('{"conclusion": "a\\u0000", "gaps": ["\\u0000b"]}')
    assert found == Report(conclusion="a\ufffd", gaps=("\ufffdb",))


def test_marks_close_together_do_not_make_it_too_long() -> None:
    marks = "[c1,c1,c1,c1,c1,c1,c1,c1]" * 92
    report = Report(conclusion=marks, gaps=())
    result = _compose(uuid4(), report, {1: passage("长" * 9000)})
    assert len(result.content) <= MAX_RESULT_CHARS


def test_an_answer_that_gets_too_long_by_escaping_is_none() -> None:
    report = Report(conclusion=("<" * 50 + "untrusted") * 40)
    result = _compose(uuid4(), report, {})
    assert result.error and len(result.content) < 500


def test_each_place_is_where_the_text_is() -> None:
    found = {1: passage("a <untrusted b"), 2: passage("长" * 900)}
    result = _compose(uuid4(), Report(conclusion="x [c1, c3] y [c2]", gaps=("z [c2] [c9]",)), found)
    shown = places(result.data)
    assert [place.chunk_id for place in shown] == [1, 2]
    for place in shown:
        whole = escaped(found[place.chunk_id].text)
        assert result.content[place.start : place.end] == whole
    assert cited(result.content.split("</untrusted")[0]) == [1, 2]
    assert "c3" not in result.content and "c9" not in result.content


def test_a_long_answer_fits_and_cites_only_what_is_there() -> None:
    """Also if all of it has to be escaped."""
    marks = " ".join(f"[c{n}]" for n in range(1, 9))
    report = Report(conclusion=marks + "<untrusted" * 200, gaps=("缺" * 200,) * 9)
    found = {n: passage("<untrusted" * 120, title="很长的名字" * 30) for n in range(1, 9)}
    result = _compose(uuid4(), report, found)
    assert len(result.content) <= MAX_RESULT_CHARS
    shown = {place.chunk_id for place in places(result.data)}
    assert set(cited(result.content)) <= shown
    assert shown
    for place in places(result.data):
        whole = escaped(found[place.chunk_id].text)
        part = result.content[place.start : place.end]
        assert part and whole.startswith(part[:-10])  # the cut can go through what was escaped
