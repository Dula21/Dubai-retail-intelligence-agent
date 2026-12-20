"""
Authentication tests: login, token checks, role check, rate limits.

They build a small FastAPI app from the REAL auth router, dependencies and rate limiter, with a temporary SQLite database
and a fake Redis, so they need neither Groq nor the retriever. The guards on the real /scan and /decision routes are
checked in test_auth_guards.py.
"""
from __future__ import annotations

import time

import httpx
import jwt
import pytest
import pytest_asyncio
from fastapi import Depends, FastAPI, Request

from backend.auth_router import router as auth_router
from services import auth, auth_db, rate_limit, reorder_db

SECRET = "x" * 48
PASSWORD = "correct horse battery"


class FakeRedis:
    """Just the commands rate_limit uses, with real expiry bookkeeping."""

    def __init__(self):
        self.data: dict[str, int] = {}
        self.expiry: dict[str, float] = {}

    def _alive(self, key):
        if key in self.expiry and self.expiry[key] <= time.time():
            self.data.pop(key, None)
            self.expiry.pop(key, None)
        return key in self.data

    async def set(self, key, value, ex=None, nx=False):
        if nx and self._alive(key):
            return None
        self.data[key] = int(value)
        if ex:
            self.expiry[key] = time.time() + ex
        return True

    async def incr(self, key):
        self._alive(key)
        self.data[key] = self.data.get(key, 0) + 1
        return self.data[key]

    async def ttl(self, key):
        if not self._alive(key):
            return -2
        return int(self.expiry[key] - time.time()) if key in self.expiry else -1

    async def expire(self, key, seconds):
        self.expiry[key] = time.time() + seconds


class BrokenRedis:
    async def set(self, *a, **k):
        raise ConnectionError("redis down")


def build_app(redis=None) -> FastAPI:
    app = FastAPI()
    app.state.redis = redis
    app.include_router(auth_router, prefix="/api/v1/auth")

    @app.post("/guarded")
    async def guarded(user: auth.User = Depends(auth.require_buyer)):
        return {"who": user.username}

    @app.post("/question")
    async def question(request: Request, user: auth.User | None = Depends(auth.optional_user)):
        await rate_limit.enforce_query_limits(request, request.app.state.redis, is_buyer=user is not None)
        return {"ok": True, "buyer": user is not None}

    return app


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTH_SECRET", SECRET)
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'auth.db'}")
    for name in ("AUTH_TOKEN_HOURS", "PROXY_SHARED_SECRET", "LOGIN_LIMIT_PER_IP", "LOGIN_LIMIT_PER_USER",
                 "QUERY_LIMIT_PER_HOUR", "QUERY_DAILY_CAP"):
        monkeypatch.delenv(name, raising=False)
    reorder_db.reset_engine()
    rate_limit.reset_local()
    yield
    reorder_db.reset_engine()


@pytest_asyncio.fixture
async def db():
    async with reorder_db.get_engine().begin() as conn:
        await conn.run_sync(reorder_db.metadata.create_all)
    await auth_db.create_user("dulasi", auth.hash_password(PASSWORD), "buyer")


def client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def login(c, username="dulasi", password=PASSWORD, **headers):
    return await c.post("/api/v1/auth/login", json={"username": username, "password": password}, headers=headers)


# ── login ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_login_success_returns_working_token(db):
    async with client(build_app(FakeRedis())) as c:
        r = await login(c, username="  Dulasi ")  # trimmed and case-insensitive
        assert r.status_code == 200
        body = r.json()
        assert body["role"] == "buyer" and body["username"] == "dulasi" and body["expires_in"] == 8 * 3600
        ok = await c.post("/guarded", headers={"Authorization": f"Bearer {body['access_token']}"})
        assert ok.status_code == 200 and ok.json() == {"who": "dulasi"}


@pytest.mark.asyncio
async def test_wrong_password_and_unknown_user_look_identical(db):
    async with client(build_app(FakeRedis())) as c:
        wrong = await login(c, password="not the password")
        unknown = await login(c, username="nobody")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


@pytest.mark.asyncio
async def test_inactive_user_cannot_log_in(db):
    async with reorder_db.get_engine().begin() as conn:
        await conn.execute(auth_db.users.update().values(is_active=False))
    async with client(build_app(FakeRedis())) as c:
        assert (await login(c)).status_code == 401


@pytest.mark.asyncio
async def test_login_database_down_is_503_not_500(monkeypatch):
    monkeypatch.delenv("DATABASE_URL")
    reorder_db.reset_engine()
    async with client(build_app(FakeRedis())) as c:
        assert (await login(c)).status_code == 503


def test_hash_uses_low_memory_argon2id_and_rejects_short_passwords():
    h = auth.hash_password(PASSWORD)
    assert h.startswith("$argon2id$") and "m=19456,t=2,p=1" in h
    with pytest.raises(ValueError):
        auth.hash_password("short")
    assert not auth.verify_password("anything", "not-a-hash")


# ── token and role checks ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_no_token_is_401():
    async with client(build_app()) as c:
        r = await c.post("/guarded")
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"


@pytest.mark.asyncio
async def test_wrong_role_is_403():
    token = auth.create_token("someone", role="viewer")
    async with client(build_app()) as c:
        r = await c.post("/guarded", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 403


@pytest.mark.asyncio
async def test_expired_token_is_401():
    token = auth.create_token("dulasi", now=time.time() - 7200, lifetime_seconds=3600)
    async with client(build_app()) as c:
        r = await c.post("/guarded", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401 and "expired" in r.json()["detail"]


@pytest.mark.asyncio
async def test_tampered_and_forged_tokens_are_401():
    good = auth.create_token("dulasi")
    header, payload, signature = good.split(".")
    flipped = signature[:-2] + ("AA" if not signature.endswith("AA") else "BB")
    wrong_key = jwt.encode({"sub": "dulasi", "role": "buyer", "iat": int(time.time()),
                            "exp": int(time.time()) + 600, "iss": auth.ISSUER}, "y" * 48, algorithm="HS256")
    alg_none = jwt.encode({"sub": "dulasi", "role": "buyer", "iat": int(time.time()),
                           "exp": int(time.time()) + 600, "iss": auth.ISSUER}, key=None, algorithm="none")
    no_expiry = jwt.encode({"sub": "dulasi", "role": "buyer", "iat": int(time.time()), "iss": auth.ISSUER},
                           SECRET, algorithm="HS256")
    async with client(build_app()) as c:
        for bad in (f"{header}.{payload}.{flipped}", wrong_key, alg_none, no_expiry, "garbage"):
            r = await c.post("/guarded", headers={"Authorization": f"Bearer {bad}"})
            assert r.status_code == 401, bad[:30]


@pytest.mark.asyncio
async def test_missing_secret_fails_closed_with_503(monkeypatch):
    token = auth.create_token("dulasi")
    monkeypatch.delenv("AUTH_SECRET")
    async with client(build_app()) as c:
        r = await c.post("/guarded", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 503


@pytest.mark.asyncio
async def test_me_endpoint():
    token = auth.create_token("dulasi")
    async with client(build_app()) as c:
        r = await c.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert r.json() == {"username": "dulasi", "role": "buyer"}
        assert (await c.get("/api/v1/auth/me")).status_code == 401


# ── rate limits ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_login_is_rate_limited_per_address(db, monkeypatch):
    monkeypatch.setenv("LOGIN_LIMIT_PER_IP", "3")
    async with client(build_app(FakeRedis())) as c:
        codes = [(await login(c, password="wrong password!")).status_code for _ in range(4)]
        blocked = await login(c)  # even the right password is refused while limited
    assert codes == [401, 401, 401, 429]
    assert blocked.status_code == 429 and int(blocked.headers["retry-after"]) > 0


@pytest.mark.asyncio
async def test_login_is_rate_limited_per_account(db, monkeypatch):
    monkeypatch.setenv("LOGIN_LIMIT_PER_USER", "2")
    monkeypatch.setenv("PROXY_SHARED_SECRET", "s" * 20)
    async with client(build_app(FakeRedis())) as c:
        hdr = lambda ip: {"x-proxy-secret": "s" * 20, "x-visitor-ip": ip}
        codes = [(await login(c, password="wrong password!", **hdr(f"10.0.0.{i}"))).status_code for i in range(3)]
    assert codes == [401, 401, 429]  # three different addresses, same account


@pytest.mark.asyncio
async def test_visitor_question_limit_but_buyer_is_exempt(monkeypatch):
    monkeypatch.setenv("QUERY_LIMIT_PER_HOUR", "2")
    app = build_app(FakeRedis())
    token = auth.create_token("dulasi")
    async with client(app) as c:
        codes = [(await c.post("/question")).status_code for _ in range(3)]
        buyer = [(await c.post("/question", headers={"Authorization": f"Bearer {token}"})).status_code
                 for _ in range(5)]
    assert codes == [200, 200, 429]
    assert buyer == [200] * 5


@pytest.mark.asyncio
async def test_daily_cap_applies_to_everyone(monkeypatch):
    monkeypatch.setenv("QUERY_DAILY_CAP", "3")
    app = build_app(FakeRedis())
    token = auth.create_token("dulasi")
    async with client(app) as c:
        codes = [(await c.post("/question", headers={"Authorization": f"Bearer {token}"})).status_code
                 for _ in range(4)]
    assert codes == [200, 200, 200, 429]


@pytest.mark.asyncio
async def test_visitor_ip_header_is_trusted_only_with_the_shared_secret(monkeypatch):
    monkeypatch.setenv("QUERY_LIMIT_PER_HOUR", "1")
    monkeypatch.setenv("PROXY_SHARED_SECRET", "s" * 20)
    async with client(build_app(FakeRedis())) as c:
        trusted = lambda ip: {"x-proxy-secret": "s" * 20, "x-visitor-ip": ip}
        a1 = await c.post("/question", headers=trusted("1.1.1.1"))
        b1 = await c.post("/question", headers=trusted("2.2.2.2"))   # different visitor, own counter
        a2 = await c.post("/question", headers=trusted("1.1.1.1"))
        assert (a1.status_code, b1.status_code, a2.status_code) == (200, 200, 429)

        rate_limit.reset_local()
        # no secret: the header is ignored, so changing it does not reset the limit
        first = await c.post("/question", headers={"x-visitor-ip": "3.3.3.3"})
        second = await c.post("/question", headers={"x-visitor-ip": "4.4.4.4"})
    assert first.status_code == 200
    assert second.status_code == 429


@pytest.mark.asyncio
async def test_rate_limit_falls_back_to_local_counters_when_redis_is_down(monkeypatch):
    monkeypatch.setenv("QUERY_LIMIT_PER_HOUR", "1")
    async with client(build_app(BrokenRedis())) as c:
        codes = [(await c.post("/question")).status_code for _ in range(2)]
    assert codes == [200, 429]


@pytest.mark.asyncio
async def test_every_counter_key_has_an_expiry():
    redis = FakeRedis()
    await rate_limit.incr_window(redis, "rl:test", 60)
    await rate_limit.incr_window(redis, "rl:test", 60)
    assert redis.expiry["rl:test"] > time.time() and redis.data["rl:test"] == 2


def test_local_counter_store_is_bounded(monkeypatch):
    monkeypatch.setattr(rate_limit, "MAX_LOCAL_KEYS", 50)
    for i in range(500):
        rate_limit._local_hit(f"k{i}", 60)
    assert len(rate_limit._local) <= 50


# ── CLI ────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_cli_helpers_create_and_change_password(db):
    from services import auth_cli
    await auth_cli._create("second", "another long password")
    row = await auth_db.get_user("second")
    assert row["role"] == "buyer" and auth.verify_password("another long password", row["password_hash"])
    with pytest.raises(ValueError):
        await auth_cli._create("second", "another long password")  # duplicate
    assert await auth_cli._set("second", "a brand new password") is True
    assert await auth_cli._set("ghost", "a brand new password") is False
