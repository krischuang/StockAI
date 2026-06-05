"""Redis publisher for the live trader — prices and trade events."""

import json
import logging
import os
from datetime import datetime

logger = logging.getLogger(__name__)

_redis = None
_disabled = False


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
        logger.warning("Redis unavailable (%s) — price publishing disabled", exc)
        _disabled = True
    return _redis


def push_prices(prices: dict[str, float], ttl: int = 3600) -> None:
    """Publish latest close prices to Redis hash prices:latest."""
    r = _client()
    if r is None:
        return
    try:
        r.hset("prices:latest", mapping={k: str(v) for k, v in prices.items()})
        r.expire("prices:latest", ttl)
        logger.debug("Pushed %d prices to Redis", len(prices))
    except Exception as exc:
        logger.debug("Redis push_prices failed: %s", exc)


def push_signals(signals: list, strategy_name: str) -> None:
    """Publish generated signals to platform:signals channel."""
    r = _client()
    if r is None:
        return
    try:
        payload = {
            "timestamp": datetime.utcnow().isoformat(),
            "strategy": strategy_name,
            "signals": [
                {"symbol": s.symbol, "action": s.action,
                 "strength": s.strength, "reason": s.reason}
                for s in signals
            ],
        }
        r.publish("platform:signals", json.dumps(payload))
    except Exception as exc:
        logger.debug("Redis push_signals failed: %s", exc)


def push_trades(decisions: list, executed_count: int) -> None:
    """Publish executed trade decisions to platform:trades channel."""
    r = _client()
    if r is None:
        return
    try:
        actionable = [d for d in decisions if d.action != "hold"]
        payload = {
            "timestamp": datetime.utcnow().isoformat(),
            "executed": executed_count,
            "decisions": [
                {"symbol": d.symbol, "action": d.action,
                 "shares": d.shares, "reason": d.reason}
                for d in actionable
            ],
        }
        r.publish("platform:trades", json.dumps(payload))
    except Exception as exc:
        logger.debug("Redis push_trades failed: %s", exc)
