"""The HTTP API (Plan.md §11, T1.7). Start it with ``python -m polaris.api``."""

from __future__ import annotations

import socket
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from polaris.api.auth import Authenticator
from polaris.api.errors import BodyLimit, add_error_handlers
from polaris.api.routes import public, router
from polaris.api.service import Service
from polaris.api.sse import StreamOptions
from polaris.core.loop import AgentLoop
from polaris.db import create_engine

MAX_BODY_BYTES = 256 * 1024  # a message of the allowed length fits, whatever its encoding

# Streams end by themselves on shutdown. This is for requests that do not.
_SHUTDOWN_TIMEOUT_S = 5


def create_app(
    database_url: str,
    loop: AgentLoop,
    tokens: Mapping[str, str],
    *,
    stream_options: StreamOptions | None = None,
) -> FastAPI:
    """``tokens`` maps each API token to its user id."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_engine(database_url)
        service = Service(engine, loop, stream_options=stream_options)
        app.state.service = service
        try:
            await service.start()
            yield
        finally:
            await service.stop()
            await engine.dispose()

    app = FastAPI(title="Polaris", lifespan=lifespan)
    app.add_middleware(BodyLimit, max_bytes=MAX_BODY_BYTES)
    app.state.authenticate = Authenticator(tokens)
    add_error_handlers(app)
    app.include_router(public)
    app.include_router(router)
    return app


class Server(uvicorn.Server):
    """Ends the event streams first when it shuts down.

    uvicorn waits for open requests before it tells the application (``lifespan``) about
    the shutdown, and an event stream would stay open until then.
    """

    def __init__(self, app: FastAPI, host: str, port: int):
        super().__init__(
            uvicorn.Config(app, host=host, port=port, timeout_graceful_shutdown=_SHUTDOWN_TIMEOUT_S)
        )
        self._app = app

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        self._app.state.service.broadcaster.close()
        await super().shutdown(sockets)
