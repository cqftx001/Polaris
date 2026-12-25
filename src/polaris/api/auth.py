"""Static bearer tokens. Each belongs to one user (T1.7). There is no login."""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Mapping

from fastapi import Request

from polaris.api.errors import ApiError


class Unauthorized(ApiError):
    def __init__(self) -> None:
        super().__init__(401, "unauthorized", "Send a valid token: Authorization: Bearer <token>")


class Authenticator:
    def __init__(self, tokens: Mapping[str, str]):
        if not tokens:
            raise ValueError("at least one API token is required")
        self._users = [(_digest(token), user) for token, user in tokens.items()]

    def __call__(self, request: Request) -> str:
        """The user id. A FastAPI dependency."""
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        given = _digest(token.strip())
        user_id = None
        for expected, user in self._users:  # always all of them, so the time says nothing
            if hmac.compare_digest(given, expected):
                user_id = user
        if user_id is None or scheme.lower() != "bearer":
            raise Unauthorized
        return user_id


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()
