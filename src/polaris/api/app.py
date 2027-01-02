"""The HTTP API. Start it with ``python -m polaris.api``."""

from __future__ import annotations

import asyncio
import logging
import socket
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.telemetry import TelemetryConfig
from sqlalchemy.exc import InterfaceError, OperationalError
from uvicorn.protocols.http.h11_impl import H11Protocol

from polaris.api.auth import Authenticator
from polaris.api.errors import BodyLimit, add_error_handlers
from polaris.api.routes import DOCUMENTS_PATH, public, router
from polaris.api.schemas import MAX_MESSAGE_CHARS
from polaris.api.service import CannotStart, Service
from polaris.api.sse import StreamOptions
from polaris.api.web import WEB_DIR, add_web_page
from polaris.core.loop import AgentLoop
from polaris.core.quota import QuotaOptions
from polaris.core.scheduler import PoolOptions
from polaris.core.worker import WorkerAlreadyRunning
from polaris.db import create_engine
from polaris.ext.mcp_host.host import McpHost
from polaris.ext.skills import Skill
from polaris.memory.curator import MemoryOptions
from polaris.model.embedding import EmbeddingGateway
from polaris.rag.parsing import MAX_FILE_BYTES
from polaris.rag.refine import Refinements
from polaris.skills.learner import SkillOptions
from polaris.tools.sandbox import Sandbox
from polaris.workflow.definition import Workflow

# A message of the allowed length fits, whatever its encoding: a character outside the
# basic plane takes 12 bytes as JSON escapes.
MAX_BODY_BYTES = 12 * MAX_MESSAGE_CHARS + 4096
MAX_UPLOAD_BYTES = MAX_FILE_BYTES + 4096  # with the form around the file

# Streams end by themselves on shutdown. This is for requests that do not.
_SHUTDOWN_TIMEOUT_S = 5
_STALLED_AT_SHUTDOWN_S = 1.0

logger = logging.getLogger(__name__)


def create_app(
    database_url: str,
    loop: AgentLoop,
    tokens: Mapping[str, str],
    *,
    stream_options: StreamOptions | None = None,
    approval_ttl: timedelta = timedelta(hours=24),
    embeddings: EmbeddingGateway | None = None,
    skills: Sequence[Skill] = (),
    mcp: McpHost | None = None,
    sandbox: Sandbox | None = None,
    memory: MemoryOptions | None = None,
    workflows: Sequence[Workflow] = (),
    refinements: Refinements | None = None,
    pool: PoolOptions | None = None,
    quota: QuotaOptions | None = None,
    skill_learning: SkillOptions | None = None,
    agents: bool = False,
    local_time: Callable[[datetime], datetime] | None = None,
    on_stop: Callable[[], Awaitable[None]] | None = None,
    web_dir: Path = WEB_DIR,
) -> FastAPI:
    """``tokens`` maps each API token to its user id. Without ``embeddings`` the server takes no
    documents, without ``memory`` it remembers no conversations, without ``quota`` it counts the
    tokens of each day but does not limit them, without ``skill_learning`` it writes no drafts of
    skills. ``agents``: a conversation can hand tasks to other agents. ``local_time``: of the
    users, to tell the model when a question was asked. ``on_stop`` runs after the last run.
    """
    options = stream_options or (StreamOptions(poll_s=0.3) if pool else StreamOptions())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # uvicorn only gets the traceback as text, of which the log keeps nothing.
        try:
            engine = create_engine(database_url)
            service = Service(
                engine,
                loop,
                stream_options=options,
                approval_ttl=approval_ttl,
                embeddings=embeddings,
                skills=skills,
                mcp=mcp,
                sandbox=sandbox,
                memory=memory,
                workflows=workflows,
                refinements=refinements,
                pool=pool,
                quota=quota,
                skill_learning=skill_learning,
                agents=agents,
                local_time=local_time,
            )
            app.state.service = service
            try:
                await service.start()
                yield
            finally:
                await service.stop()
                await engine.dispose()
                if on_stop:
                    await on_stop()
        except (CannotStart, WorkerAlreadyRunning) as error:
            logger.critical("cannot start: %s", str(error))  # the text is our own
            raise
        except (OperationalError, InterfaceError):
            logger.critical("the database does not answer", exc_info=True)
            raise
        except Exception:
            logger.critical("the server could not start or stop properly", exc_info=True)
            raise

    # FastAPI has telemetry of its own, which an environment variable can switch on. It
    # would export the messages of exceptions.
    telemetry = TelemetryConfig(auto_configure=False, tracing=False, metrics=False, logs=False)
    app = FastAPI(title="Polaris", lifespan=lifespan, telemetry=telemetry)
    app.add_middleware(
        BodyLimit, max_bytes=MAX_BODY_BYTES, larger={DOCUMENTS_PATH: MAX_UPLOAD_BYTES}
    )
    app.state.stream_options = options
    app.state.authenticate = Authenticator(tokens)
    add_error_handlers(app)
    app.include_router(public)
    app.include_router(router)
    add_web_page(app, web_dir)
    return app


class Connection(H11Protocol):
    """Drops a client that stops reading.

    uvicorn would wait for it for ever: closing a connection first sends what is still in
    its buffer. asyncio calls ``pause_writing`` when the buffer is full and
    ``resume_writing`` once the client has taken most of it.
    """

    write_timeout_s = 30.0
    _stalled: asyncio.TimerHandle | None = None

    def pause_writing(self) -> None:
        super().pause_writing()
        self._drop_in(self.write_timeout_s)

    def resume_writing(self) -> None:
        self._keep()
        super().resume_writing()

    def connection_lost(self, exc: Exception | None) -> None:
        self._keep()
        super().connection_lost(exc)

    def shutdown(self) -> None:
        super().shutdown()
        if self._stalled:
            self._drop_in(min(self.write_timeout_s, _STALLED_AT_SHUTDOWN_S))

    def _drop_in(self, seconds: float) -> None:
        self._keep()
        self._stalled = self.loop.call_later(seconds, self._drop)

    def _keep(self) -> None:
        if self._stalled:
            self._stalled.cancel()
            self._stalled = None

    def _drop(self) -> None:
        logger.warning("disconnected a client that stopped reading")
        self.transport.abort()


class Server(uvicorn.Server):
    """Ends the event streams first when it shuts down.

    uvicorn waits for open requests before it tells the application (``lifespan``) about
    the shutdown, and an event stream would stay open until then.
    """

    def __init__(self, app: FastAPI, host: str, port: int):
        timeout = app.state.stream_options.send_timeout_s
        super().__init__(
            uvicorn.Config(
                app,
                host=host,
                port=port,
                http=type("Connection", (Connection,), {"write_timeout_s": timeout}),
                timeout_graceful_shutdown=_SHUTDOWN_TIMEOUT_S,
                log_config=None,  # see observability.logs
                ws="none",  # there are no WebSockets here, and uvicorn logs their whole URL
            )
        )
        self._app = app
        self.coordinator_failed = False

    async def on_tick(self, counter: int) -> bool:
        if self._app.state.service.coordinator_failed:
            self.coordinator_failed = True
            return True
        return await super().on_tick(counter)

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        self._app.state.service.broadcaster.close()
        await super().shutdown(sockets)
