"""One format for every error: ``{"error": {"code", "message", "details"?}}``."""

from __future__ import annotations

import http
import logging
from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeout
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from polaris.core.journal import IdempotencyConflict, JournalError, RunNotFound
from polaris.core.sessions import QueueFull, SessionBusy, SessionNotFound
from polaris.memory.facts import Fact, FactNotFound, TooMuchPinned
from polaris.rag.documents import DocumentNotFound
from polaris.rag.parsing import MESSAGES, DocumentError, UnusableDocument
from polaris.rag.retrieve import VectorSearchUnavailable
from polaris.skills.store import SkillConflict, SkillNotFound
from polaris.tools.notes import NoteNotFound
from polaris.workflow.definition import InvalidInput
from polaris.workflow.manager import AnswerConflict, WorkflowNotFound

logger = logging.getLogger(__name__)


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class FactChanged(Exception):
    """The request names a version that does not hold any more."""

    def __init__(self, now: Fact):
        super().__init__(f"the fact is {now.id} now")
        self.now = now


def error_response(
    status: int, code: str, message: str, *, headers: Any = None, **details: Any
) -> JSONResponse:
    body: dict[str, Any] = {"code": code, "message": message}
    if details:
        body["details"] = details
    return JSONResponse({"error": body}, status, headers=headers)


def add_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError) -> JSONResponse:
        headers = {"WWW-Authenticate": "Bearer"} if exc.status == 401 else None
        return error_response(exc.status, exc.code, exc.message, headers=headers)

    @app.exception_handler(SessionNotFound)
    async def no_session(request: Request, exc: SessionNotFound) -> JSONResponse:
        return error_response(404, "not_found", "There is no such session.")

    @app.exception_handler(RunNotFound)
    async def no_run(request: Request, exc: RunNotFound) -> JSONResponse:
        return error_response(404, "not_found", "There is no such run.")

    @app.exception_handler(DocumentNotFound)
    async def no_document(request: Request, exc: DocumentNotFound) -> JSONResponse:
        return error_response(404, "not_found", "There is no such document.")

    @app.exception_handler(FactNotFound)
    async def no_fact(request: Request, exc: FactNotFound) -> JSONResponse:
        return error_response(404, "not_found", "There is no such fact.")

    @app.exception_handler(FactChanged)
    async def fact_changed(request: Request, exc: FactChanged) -> JSONResponse:
        message = "The fact has changed since. Look at what holds now, then try again with its id."
        current = exc.now.model_dump(mode="json")
        return error_response(409, "fact_changed", message, current=current)

    @app.exception_handler(TooMuchPinned)
    async def too_much_pinned(request: Request, exc: TooMuchPinned) -> JSONResponse:
        message = "The pinned facts would be too many or too long. Unpin or shorten one first."
        return error_response(409, "too_much_pinned", message)

    @app.exception_handler(NoteNotFound)
    async def no_note(request: Request, exc: NoteNotFound) -> JSONResponse:
        return error_response(404, "not_found", "There is no such note.")

    @app.exception_handler(SkillNotFound)
    async def no_skill(request: Request, exc: SkillNotFound) -> JSONResponse:
        return error_response(404, "not_found", "There is no such skill.")

    @app.exception_handler(SkillConflict)
    async def skill_conflict(request: Request, exc: SkillConflict) -> JSONResponse:
        return error_response(409, exc.code, f"Not possible: {exc}.")  # the text is our own

    @app.exception_handler(WorkflowNotFound)
    async def no_workflow(request: Request, exc: WorkflowNotFound) -> JSONResponse:
        return error_response(404, "not_found", "There is no such workflow.")

    @app.exception_handler(InvalidInput)
    async def invalid_input(request: Request, exc: InvalidInput) -> JSONResponse:
        return error_response(422, "invalid_request", str(exc))  # the text is our own

    @app.exception_handler(AnswerConflict)
    async def answer_conflict(request: Request, exc: AnswerConflict) -> JSONResponse:
        return error_response(409, "conflict", "The workflow does not wait for this answer.")

    @app.exception_handler(VectorSearchUnavailable)
    async def no_vectors(request: Request, exc: VectorSearchUnavailable) -> JSONResponse:
        message = "The embedding service is not set up or does not answer."
        return error_response(503, "embeddings_unavailable", message)

    @app.exception_handler(UnusableDocument)
    async def unusable(request: Request, exc: UnusableDocument) -> JSONResponse:
        unsupported = exc.reason is DocumentError.UNSUPPORTED
        return error_response(415 if unsupported else 422, exc.reason, MESSAGES[exc.reason])

    @app.exception_handler(QueueFull)
    async def overloaded(request: Request, exc: QueueFull) -> JSONResponse:
        return error_response(429, "queue_full", "The queue is full. Try again later.")

    @app.exception_handler(SessionBusy)
    async def busy(request: Request, exc: SessionBusy) -> JSONResponse:
        message = "The session has a run that has not ended. Wait for it or cancel it."
        return error_response(409, "session_busy", message, active_run_id=str(exc.run_id))

    @app.exception_handler(IdempotencyConflict)
    async def key_conflict(request: Request, exc: IdempotencyConflict) -> JSONResponse:
        message = "This Idempotency-Key was used for a different request."
        return error_response(409, "idempotency_conflict", message)

    @app.exception_handler(JournalError)
    async def conflict(request: Request, exc: JournalError) -> JSONResponse:
        logger.info("rejected: %s", str(exc))  # the text is our own
        return error_response(409, "conflict", "The run's current state does not allow this.")

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Without the rejected values: they may be large or private.
        problems = [
            {"field": ".".join(str(part) for part in e["loc"]), "message": e["msg"]}
            for e in exc.errors()
        ]
        return error_response(
            422, "invalid_request", "The request is not valid.", problems=problems
        )

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        status = http.HTTPStatus(exc.status_code)
        code = status.name.lower().removeprefix("request_").replace("entity", "content")
        return error_response(exc.status_code, code, f"{status.phrase}.", headers=exc.headers)

    async def no_database(request: Request, exc: Exception) -> JSONResponse:
        # Also a query that took too long. Whether a write went through is not known.
        logger.error("database error: %s", exc)
        message = "The database did not answer. Try again, with the same Idempotency-Key if any."
        return error_response(503, "database_unavailable", message)

    for error in (OperationalError, InterfaceError, PoolTimeout):
        app.add_exception_handler(error, no_database)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        # Starlette logs the exception itself.
        return error_response(500, "internal_error", "Something went wrong on the server.")


class BodyLimit:
    """Middleware that rejects large bodies. FastAPI's own always answers in plain text."""

    def __init__(self, app: ASGIApp, max_bytes: int, larger: Mapping[str, int]):
        """``larger``: the limits of paths that take more."""
        self._app = app
        self._max_bytes = max_bytes
        self._larger = larger

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self._app(scope, receive, send)
        max_bytes = self._larger.get(scope["path"], self._max_bytes)
        length = Headers(scope=scope).get("content-length", "0")
        if length.isdigit() and int(length) > max_bytes:
            response = error_response(413, "content_too_large", "The request body is too large.")
            return await response(scope, receive, send)
        received = 0

        async def receive_within_limit() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > max_bytes:  # sent in chunks, without its length
                raise HTTPException(413)
            return message

        await self._app(scope, receive_within_limit, send)
