"""Sends the traces to an OpenTelemetry collector, if one is configured (T1.9)."""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Awaitable, Callable
from urllib.parse import urlsplit

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter

from polaris.observability import tracing

# A crash loses the spans of about this long.
_EXPORT_EVERY_MS = 1000
_FLUSH_LIMIT_S = 1.0


def configured() -> bool:
    """Raises ValueError, without quoting the URL, which can hold a password."""
    if os.environ.get("OTEL_TRACES_EXPORTER", "").strip().lower() == "none":
        return False
    for name in ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_ENDPOINT"):
        if url := os.environ.get(name):
            parts = urlsplit(url)
            if parts.scheme not in {"http", "https"} or not parts.hostname:
                raise ValueError(f"{name} must be an http or https URL")
            return True
    return False


def start(exporter: SpanExporter | None = None) -> Callable[[], Awaitable[None]]:
    """Export from a thread of its own. Returns what to call at the end.

    If the collector is slow or down, the queue fills up and spans are lost, nothing else.
    The exporter reads its settings from OpenTelemetry's environment variables.
    """
    provider = tracing.create_provider()
    provider.add_span_processor(
        BatchSpanProcessor(exporter or OTLPSpanExporter(), schedule_delay_millis=_EXPORT_EVERY_MS)
    )
    tracing.use(provider)

    async def stop() -> None:
        tracing.use(None)
        # Its own time limit is 30 seconds. A daemon thread does not outlive the process.
        flush = threading.Thread(target=provider.shutdown, daemon=True)
        flush.start()
        await asyncio.to_thread(flush.join, _FLUSH_LIMIT_S)

    return stop
