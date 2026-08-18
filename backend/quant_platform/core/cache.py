"""Redis cache — graceful no-op when Redis is unavailable."""

import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_redis = None
_disabled = False   # set True after a failed ping so we stop retrying


def _client():
    global _redis, _disabled
    if _disabled:
        return None
    if _redis is not None:
        return _redis
    try:
        import redis as _lib
        url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
        c = _lib.Redis.from_url(url, decode_responses=True,
                                socket_connect_timeout=2, socket_timeout=2)
        c.ping()
        _redis = c
        logger.info("Redis connected: %s", url)
    except Exception as exc:
        logger.warning("Redis unavailable (%s) — running without cache", exc)
        _disabled = True
    return _redis


# ── Basic key/value ───────────────────────────────────────────────────────────

def get(key: str) -> Any | None:
    r = _client()
    if r is None:
        return None
    try:
        raw = r.get(key)
        return json.loads(raw) if raw is not None else None
    except Exception as exc:
        logger.debug("Redis GET %s: %s", key, exc)
        return None


def set(key: str, value: Any, ttl: int = 60) -> None:
    r = _client()
    if r is None:
        return
    try:
        r.setex(key, ttl, json.dumps(value, default=str))
    except Exception as exc:
        logger.debug("Redis SET %s: %s", key, exc)


def delete(key: str) -> None:
    r = _client()
    if r is None:
        return
    try:
        r.delete(key)
    except Exception as exc:
        logger.debug("Redis DEL %s: %s", key, exc)


def delete_pattern(pattern: str) -> None:
    r = _client()
    if r is None:
        return
    try:
        keys = r.keys(pattern)
        if keys:
            r.delete(*keys)
    except Exception as exc:
        logger.debug("Redis DEL pattern %s: %s", pattern, exc)


# ── Live price hash ───────────────────────────────────────────────────────────

def set_prices(prices: dict[str, float], ttl: int = 3600) -> None:
    """Store latest prices as a Redis hash (symbol → price string)."""
    r = _client()
    if r is None:
        return
    try:
        r.hset("prices:latest", mapping={k: str(v) for k, v in prices.items()})
        r.expire("prices:latest", ttl)
    except Exception as exc:
        logger.debug("Redis HSET prices:latest: %s", exc)


def get_prices() -> dict[str, float]:
    """Return the latest price hash as {symbol: float}."""
    r = _client()
    if r is None:
        return {}
    try:
        raw = r.hgetall("prices:latest")
        return {k: float(v) for k, v in raw.items()}
    except Exception as exc:
        logger.debug("Redis HGETALL prices:latest: %s", exc)
        return {}


# ── Pub/Sub ───────────────────────────────────────────────────────────────────

def publish(channel: str, message: Any) -> None:
    r = _client()
    if r is None:
        return
    try:
        r.publish(channel, json.dumps(message, default=str))
    except Exception as exc:
        logger.debug("Redis PUBLISH %s: %s", channel, exc)
