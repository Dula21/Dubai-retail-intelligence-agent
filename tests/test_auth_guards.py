"""
The real routes are guarded: /scan and /decision need the buyer role, reading stays public.
Runs against the real app object (needs the full image: chromadb etc.). No lifespan is started, so no model loads, and
the guard refuses before any handler code runs.
"""
from __future__ import annotations

import httpx
import pytest

pytest.importorskip("chromadb")

from backend.main import app  # noqa: E402
from services import auth  # noqa: E402

SECRET = "x" * 48


@pytest.fixture(autouse=True)
def _secret(monkeypatch):
    monkeypatch.setenv("AUTH_SECRET", SECRET)


def _client():
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


GUARDED = [("POST", "/api/v1/agent/scan", {}),
           ("POST", "/api/v1/agent/recommendations/rec_x/decision", {"decision": "approve", "actor": "someone"})]


@pytest.mark.asyncio
@pytest.mark.parametrize("method,path,body", GUARDED)
async def test_guarded_routes_refuse_without_token(method, path, body):
    async with _client() as c:
        assert (await c.request(method, path, json=body)).status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize("method,path,body", GUARDED)
async def test_guarded_routes_refuse_wrong_role(method, path, body):
    token = auth.create_token("x", role="viewer")
    async with _client() as c:
        r = await c.request(method, path, json=body, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 403


@pytest.mark.asyncio
async def test_login_route_is_registered():
    async with _client() as c:
        r = await c.post("/api/v1/auth/login", json={"username": "", "password": ""})
    assert r.status_code == 422  # reached the login route (validation), not 404
