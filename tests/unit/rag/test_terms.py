from __future__ import annotations

from polaris.rag.terms import MAX_TERM_CHARS, terms, tsvector


def test_chinese_and_english() -> None:
    found = terms("InnoDB的数据库索引，Ｃ＋＋ and C#, B+树 3.12")
    assert {"innodb", "数据", "据库", "数据库", "索引", "c++", "c", "c#", "树", "3.12"} <= set(
        found
    )
    assert not {"，", " ", ","} & set(found)
    # The words inside a long one come first, so a query for either finds it.
    assert found.index("数据") < found.index("数据库")


def test_identifiers_are_found_whole_and_by_part() -> None:
    assert terms("putIfAbsent()") == ["putifabsent", "put", "if", "absent"]
    assert terms("max_total_tokens") == ["max_total_tokens", "max", "total", "tokens"]
    assert terms("HTTPServer utf8 été") == ["httpserver", "http", "server", "utf8", "été"]


def test_versions_are_found_with_and_without_the_name() -> None:
    assert terms("Python3.12") == ["python3.12", "python3", "python", "3.12"]
    for text, query in (("TLS1.3", "1.3"), ("v1.2.4", "1.2.4"), ("用Python3.12写", "3.12 python3")):
        assert set(terms(query)) <= set(terms(text))


def test_a_query_gets_the_same_terms_as_the_text() -> None:
    text = "ConcurrentHashMap 在并发场景下的扩容机制"
    assert set(terms("并发 concurrenthashmap 扩容")) <= set(terms(text))


def test_long_runs_are_cut() -> None:
    [term] = terms("x" * 5000)
    assert len(term) == MAX_TERM_CHARS


def test_tsvector() -> None:
    assert tsvector(["b", "a'\\", "b"]) == "'b':1,3 'a''\\\\':2"
    assert tsvector([]) == ""
    many = tsvector(["a"] * 20_000 + ["b"])
    assert many.count(",") == 255
    assert many.endswith("'b':16383")
