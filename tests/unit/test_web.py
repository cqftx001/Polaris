"""The chat page and its headers. No database: these routes do not use the service."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
from fastapi import FastAPI

from polaris.api.app import create_app
from polaris.core.loop import AgentLoop
from polaris.model.gateway import ModelGateway
from polaris.model.mock import MockProvider
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import ToolRegistry

SECRET = "not for the browser"


def app_for(web_dir: Path) -> FastAPI:
    loop = AgentLoop(ModelGateway(MockProvider([])), ToolExecutor(ToolRegistry()))
    return create_app("postgresql+psycopg://nowhere/none", loop, {"t" * 32: "me"}, web_dir=web_dir)


@pytest.fixture
def dist(tmp_path: Path) -> Path:
    directory = tmp_path / "dist"
    (directory / "assets").mkdir(parents=True)
    (directory / "index.html").write_text("<!doctype html><title>Polaris</title>")
    (directory / "assets" / "app-1a2b.js").write_text("export {}")
    (tmp_path / "secret.txt").write_text(SECRET)
    return directory


@pytest.fixture
async def client(dist: Path) -> AsyncIterator[httpx2.AsyncClient]:
    transport = httpx2.ASGITransport(app=app_for(dist))
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


def check_headers(answer: httpx2.Response) -> None:
    policy = dict(
        part.strip().split(" ", 1) for part in answer.headers["content-security-policy"].split(";")
    )
    assert policy == {
        "default-src": "'none'",
        "script-src": "'self'",
        "style-src": "'self'",
        "img-src": "'self'",
        "connect-src": "'self'",
        "base-uri": "'none'",
        "form-action": "'none'",
        "frame-ancestors": "'none'",
    }
    assert answer.headers["x-content-type-options"] == "nosniff"
    assert answer.headers["referrer-policy"] == "no-referrer"


async def test_the_page_and_its_files(client: httpx2.AsyncClient) -> None:
    page = await client.get("/")
    assert (page.status_code, page.headers["cache-control"]) == (200, "no-cache")
    assert page.headers["content-type"].startswith("text/html")
    assert "Polaris" in page.text
    check_headers(page)

    script = await client.get("/assets/app-1a2b.js")
    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]
    assert "immutable" in script.headers["cache-control"]
    check_headers(script)


@pytest.mark.parametrize(
    "path",
    [
        "/assets/%2e%2e/index.html",
        "/assets/%2e%2e/%2e%2e/secret.txt",
        "/assets/..%2f..%2fsecret.txt",
        "/assets/%2fetc/hosts",
        "/assets/link.txt",
        "/assets/folder/secret.txt",
        "/assets/nothing.js",
        "/assets/",
        "/index.html",
    ],
)
async def test_nothing_else_is_served(client: httpx2.AsyncClient, dist: Path, path: str) -> None:
    (dist / "assets" / "link.txt").symlink_to(dist.parent / "secret.txt")
    (dist / "assets" / "folder").symlink_to(dist.parent, target_is_directory=True)
    answer = await client.get(path)
    assert answer.status_code == 404, answer.text
    assert answer.json()["error"]["code"] == "not_found"


async def test_before_it_is_built_the_page_says_what_to_do(tmp_path: Path) -> None:
    transport = httpx2.ASGITransport(app=app_for(tmp_path / "dist"))
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        page = await client.get("/")
        assert page.status_code == 503
        assert page.headers["content-type"] == "text/plain; charset=utf-8"
        assert "make web" in page.text
        check_headers(page)
        assert (await client.get("/assets/app.js")).status_code == 404
        assert (await client.get("/openapi.json")).status_code == 200


async def test_the_rest_of_the_api_answers_as_before(client: httpx2.AsyncClient) -> None:
    for method in ("GET", "POST", "DELETE"):
        answer = await client.request(method, "/v1/nothing")
        assert answer.status_code == 404
        assert answer.json() == {"error": {"code": "not_found", "message": "Not Found."}}
    assert (await client.get("/v1/sessions")).status_code == 401
    assert (await client.patch("/v1/sessions")).status_code == 405
    docs = await client.get("/docs")
    assert docs.status_code == 200
    assert "content-security-policy" not in docs.headers  # its page loads scripts from a CDN
    assert "/" not in (await client.get("/openapi.json")).json()["paths"]
