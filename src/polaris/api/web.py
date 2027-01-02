"""The chat page at ``/``, as ``make web`` has built it from ``web/``.

Whatever the page shows may come from a model, a document or a web page. The page itself must
not run or load any of that; these headers are the second line, in case it ever would.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import FileResponse, PlainTextResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

WEB_DIR = Path("web/dist")

HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}
_NOT_BUILT = "网页还没有构建。请在 Polaris 的目录里运行 make web，然后刷新。\n"  # noqa: RUF001


class _Assets(StaticFiles):
    """Never leaves its directory, not even through a link. Vite puts a hash of the content in
    each name, so a file never changes."""

    async def check_config(self) -> None:
        """Not built yet is no error: then there are no files, and later there may be."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers.update(HEADERS)
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


def add_web_page(app: FastAPI, directory: Path) -> None:
    """Only ``/`` and ``/assets``, so that everything else answers as before."""

    async def page(request: Request) -> Response:
        index = directory / "index.html"
        headers = {**HEADERS, "Cache-Control": "no-cache"}
        if not index.is_file():
            return PlainTextResponse(_NOT_BUILT, 503, headers=headers)
        return FileResponse(index, headers=headers)

    app.router.routes.append(Route("/", page, include_in_schema=False))
    app.router.routes.append(
        Mount("/assets", _Assets(directory=directory / "assets", check_dir=False))
    )
