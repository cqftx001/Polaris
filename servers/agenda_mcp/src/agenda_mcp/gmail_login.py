"""One sign-in at Google, in the browser, for the right to read mail and nothing else.

The way for programs on a computer: https://developers.google.com/identity/protocols/oauth2/native-app
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx2

from agenda_mcp.mail import SCOPE, TOKEN_URL, token_path

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
_WAIT_S = 300


class LoginError(Exception):
    """The message has no secrets."""


def login(client_file: Path) -> None:
    client_id, client_secret = load_client(client_file)
    verifier, state = secrets.token_urlsafe(64), secrets.token_urlsafe(32)
    server = _Server(state)
    try:
        redirect = f"http://127.0.0.1:{server.server_port}"
        url = auth_url(client_id, redirect, state, verifier)
        print(f"Sign in at Google in your browser. If it does not open:\n{url}")
        webbrowser.open(url)
        code = server.wait()
    finally:
        server.server_close()
    data = {
        "grant_type": "authorization_code",
        "code": code,
        "code_verifier": verifier,
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": redirect,
    }
    try:
        answer = httpx2.post(TOKEN_URL, data=data, timeout=30)
    except httpx2.HTTPError as error:
        raise LoginError(f"cannot reach Google ({type(error).__name__})") from None
    if answer.status_code != 200:
        raise LoginError(f"Google refused the sign-in ({answer.status_code})")
    save(answer.json(), client_id, client_secret, token_path())
    print(f"Done. The right to read your mail is in {token_path()}.")
    print("Take it back at any time: https://myaccount.google.com/connections")


def load_client(path: Path) -> tuple[str, str]:
    try:
        client = json.loads(path.read_text())["installed"]
        return str(client["client_id"]), str(client["client_secret"])
    except OSError:
        raise LoginError(f"{path} cannot be read") from None
    except (ValueError, LookupError, TypeError):
        raise LoginError(f"{path} is not the JSON file of a client of the type desktop") from None


def auth_url(client_id: str, redirect: str, state: str, verifier: str) -> str:
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
    query = {
        "client_id": client_id,
        "redirect_uri": redirect,
        "response_type": "code",
        "scope": SCOPE,
        "state": state,
        "code_challenge": challenge.rstrip(b"=").decode(),
        "code_challenge_method": "S256",
        "access_type": "offline",
        "prompt": "consent",  # otherwise a second sign-in gives no refresh token
    }
    return f"{AUTH_URL}?{urlencode(query)}"


def save(answer: dict[str, object], client_id: str, client_secret: str, path: Path) -> None:
    if set(str(answer.get("scope", "")).split()) != {SCOPE}:
        raise LoginError("the right to read mail was not given, or more than that; nothing is kept")
    if not answer.get("refresh_token"):
        raise LoginError("Google gave no lasting permission; try again")
    saved = {
        "client_id": client_id,
        "client_secret": client_secret,
        "refresh_token": answer["refresh_token"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_suffix(".new")
    new.unlink(missing_ok=True)
    with open(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
        json.dump(saved, file)
    new.replace(path)


class _Server(HTTPServer):
    """Waits for the browser to come back from Google, on this computer only."""

    timeout = 5

    def __init__(self, state: str):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.state = state
        self.answer: dict[str, str] | None = None

    def wait(self) -> str:
        until = time.monotonic() + _WAIT_S
        while self.answer is None:
            if time.monotonic() > until:
                raise LoginError("nobody signed in within five minutes")
            self.handle_request()
        if "code" not in self.answer:
            raise LoginError("the sign-in was cancelled")
        return self.answer["code"]


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    timeout = 5  # browsers open connections that they do not use

    def do_GET(self) -> None:
        query = {name: values[0] for name, values in parse_qs(urlsplit(self.path).query).items()}
        ours = secrets.compare_digest(query.get("state", "").encode(), self.server.state.encode())
        if ours:  # anything else is not from our sign-in
            self.server.answer = query
        self.send_response(200 if ours else 404)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write("可以关掉这个页面了。".encode() if ours else b"")

    def log_message(self, format: str, *args: object) -> None:
        """Nothing: the address has the code in it."""
