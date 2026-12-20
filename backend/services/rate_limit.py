"""
services/rate_limit.py
-----------------------
Fixed-window counters on expiring Redis keys, with an in-process fallback.

Why it exists: Groq's free tier (gpt-oss-20b) allows about 1,000 requests a day for the whole project. One visitor in a
loop must not be able to use it up, and the login must not allow unlimited password guesses.

DECISION: fixed window, not sliding window or token bucket. Alternative: sliding log in a Redis sorted set. Why not: more
memory per key and more commands per request, on a 25 MB free Redis. Trade-off: a client can send up to 2x the limit
across a window boundary. Acceptable here; at scale the next step is a gateway-level limiter.

Memory safety: every key is written with an expiry (SET ... EX ... NX, then INCR), so a crash between the two commands
cannot leave a key without a TTL, and key count is bounded by (distinct clients x windows). The in-process fallback is
capped at MAX_LOCAL_KEYS. Redis down -> the in-process counters take over (per process: correct for one worker, which is
how the container runs; with several workers each would count separately).
"""

from __future__ import annotations

import hmac
import os
import time
from datetime import datetime, timezone

import structlog
from fastapi import HTTPException, Request

logger = structlog.get_logger(__name__)

MAX_LOCAL_KEYS = 10_000
_local: dict[str, tuple[int, float]] = {}  # key -> (count, reset_at)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def client_ip(request: Request) -> str:
    """
    Behind the Next.js proxy every request reaches the API from the proxy's address, so the real visitor address is
    taken from X-Visitor-IP, but ONLY when the request also carries the shared secret (PROXY_SHARED_SECRET). Without the
    secret anyone could send a made-up X-Visitor-IP and get a fresh limit every time.
    """
    secret = os.getenv("PROXY_SHARED_SECRET", "")
    sent = request.headers.get("x-proxy-secret", "")
    if secret and sent and hmac.compare_digest(sent, secret):
        visitor = request.headers.get("x-visitor-ip", "").strip()
        if visitor:
            return visitor[:64]
    return request.client.host if request.client else "unknown"


def _local_hit(key: str, window_s: int) -> tuple[int, int]:
    now = time.time()
    if len(_local) >= MAX_LOCAL_KEYS:
        for k in [k for k, (_, reset) in _local.items() if reset <= now]:
            del _local[k]
        if len(_local) >= MAX_LOCAL_KEYS:
            _local.clear()  # bounded memory beats perfect counting under a flood
    count, reset = _local.get(key, (0, 0.0))
    if reset <= now:
        count, reset = 0, now + window_s
    count += 1
    _local[key] = (count, reset)
    return count, max(1, int(reset - now))


def reset_local() -> None:
    """For tests."""
    _local.clear()


async def incr_window(redis, key: str, window_s: int) -> tuple[int, int]:
    """Count one hit in the window that `key` names. Returns (count_so_far, seconds_until_the_window_resets)."""
    if redis is not None:
        try:
            await redis.set(key, 0, ex=window_s, nx=True)
            count = int(await redis.incr(key))
            ttl = int(await redis.ttl(key))
            if ttl < 0:  # key exists without an expiry: repair it so it cannot live forever
                await redis.expire(key, window_s)
                ttl = window_s
            return count, ttl
        except Exception as exc:  # Redis is a convenience, not a dependency
            logger.warning("rate_limit_redis_failed", error=str(exc)[:120])
    return _local_hit(key, window_s)


def _too_many(message: str, retry_after: int) -> HTTPException:
    return HTTPException(status_code=429, detail=message, headers={"Retry-After": str(max(1, retry_after))})


async def enforce_login_limits(request: Request, username: str) -> None:
    redis = getattr(request.app.state, "redis", None)
    ip_limit = _env_int("LOGIN_LIMIT_PER_IP", 10)      # per 5 minutes
    user_limit = _env_int("LOGIN_LIMIT_PER_USER", 10)  # per 15 minutes
    count, ttl = await incr_window(redis, f"rl:login:ip:{client_ip(request)}", 300)
    if count > ip_limit:
        raise _too_many("too many login attempts, wait a few minutes", ttl)
    count, ttl = await incr_window(redis, f"rl:login:user:{username[:80]}", 900)
    if count > user_limit:
        raise _too_many("too many login attempts for this account, wait a few minutes", ttl)


async def enforce_query_limits(request: Request, redis, is_buyer: bool) -> None:
    """
    Called only when a question is about to use the LLM (a cache hit costs nothing, so it is not counted).
      per visitor : QUERY_LIMIT_PER_HOUR (default 20); the logged-in buyer is exempt
      whole system: QUERY_DAILY_CAP (default 800), kept under Groq's ~1,000 requests/day so scans and retries have room.
    """
    if not is_buyer:
        per_hour = _env_int("QUERY_LIMIT_PER_HOUR", 20)
        count, ttl = await incr_window(redis, f"rl:q:ip:{client_ip(request)}", 3600)
        if count > per_hour:
            raise _too_many(f"question limit reached ({per_hour} per hour), try again later", ttl)
    day = datetime.now(timezone.utc).date().isoformat()
    cap = _env_int("QUERY_DAILY_CAP", 800)
    count, ttl = await incr_window(redis, f"rl:q:day:{day}", 86400)
    if count > cap:
        raise _too_many("daily capacity for the free demo is used up, try again tomorrow", ttl)
