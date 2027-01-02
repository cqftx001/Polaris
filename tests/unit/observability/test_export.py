from __future__ import annotations

import threading
import time
from collections.abc import Iterator, Sequence
from uuid import uuid4

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from polaris.model.mock import Text
from polaris.observability import export, tracing
from tests.unit.core.test_loop import Harness

VARIABLES = (
    "OTEL_TRACES_EXPORTER",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
)


@pytest.fixture(autouse=True)
def clean(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    yield
    tracing.use(None)


def test_nothing_is_exported_unless_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not export.configured()
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    assert export.configured()
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "none")
    assert not export.configured()


@pytest.mark.parametrize("url", ["user:secret@host", "ftp://user:secret@host", "http://"])
def test_a_wrong_url_is_refused_without_quoting_it(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", url)
    with pytest.raises(ValueError, match="OTEL_EXPORTER_OTLP_ENDPOINT must be") as error:
        export.configured()
    assert "secret" not in str(error.value)


class Broken(SpanExporter):
    """Raises, or does not come back until ``release`` is set."""

    def __init__(self, *, hang: bool):
        self._hang = hang
        self.called = threading.Event()
        self.release = threading.Event()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.called.set()
        if self._hang:
            self.release.wait(30)
        raise OSError("the collector is down")


@pytest.mark.parametrize("hang", [False, True])
async def test_a_broken_collector_does_not_matter_to_a_run(hang: bool) -> None:
    exporter = Broken(hang=hang)
    stop = export.start(exporter)
    try:
        # More than the queue holds, which is 2048.
        for _ in range(3000):
            with tracing.execution(uuid4(), epoch=1, crashes=0):
                pass
        assert exporter.called.wait(10)
        harness = Harness()
        with tracing.execution(uuid4(), epoch=1, crashes=0):
            outcome = await harness.run([[Text("done")]])
        assert outcome.reason is None
        began = time.monotonic()
        await stop()
        assert time.monotonic() - began < 2  # the limit is 1 second
    finally:
        exporter.release.set()


async def test_the_last_spans_are_sent_at_the_end() -> None:
    class Kept(SpanExporter):
        names: list[str] = []  # noqa: RUF012

        def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
            self.names += [span.name for span in spans]
            return SpanExportResult.SUCCESS

    kept = Kept()
    stop = export.start(kept)
    with tracing.execution(uuid4(), epoch=1, crashes=0), tracing.step(1, replayed=False):
        pass
    await stop()
    assert kept.names == ["step", "invoke_agent polaris"]
    with tracing.execution(uuid4(), epoch=1, crashes=0):  # does not fail afterwards
        pass
