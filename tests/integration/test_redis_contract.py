from __future__ import annotations

import uuid

import pytest
import redis.asyncio as redis

from polaris.config import Settings

pytestmark = pytest.mark.integration


async def test_redis_set_get(settings: Settings) -> None:
    client = redis.from_url(settings.redis_url, decode_responses=True)
    key = f"contract:{uuid.uuid4()}"
    try:
        assert await client.ping() is True
        await client.set(key, "ok", ex=30)
        assert await client.get(key) == "ok"
    finally:
        await client.delete(key)
        await client.aclose()
