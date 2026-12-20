"""
auth_router.py
---------------
POST /api/v1/auth/login  -> short-lived signed token for the buyer
GET  /api/v1/auth/me     -> who the current token belongs to

Included in main.py with:
    from .auth_router import router as auth_router
    app.include_router(auth_router, prefix="/api/v1/auth")

The browser never sees this token: the Next.js server stores it in an httpOnly cookie and adds the Authorization header
when it proxies a request (see frontend/app/api/auth/*). Login failures use ONE message for "no such user" and "wrong
password", and are rate limited per address and per account.
"""

from __future__ import annotations

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from services import auth, auth_db, rate_limit
from services.reorder_db import DatabaseUnavailable

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["auth"])


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=80)
    password: str = Field(..., min_length=1, max_length=auth.MAX_PASSWORD_LENGTH)


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    username: str
    role: str


@router.post("/login", response_model=LoginResponse)
async def login(body: LoginRequest, request: Request) -> LoginResponse:
    username = body.username.strip().lower()
    await rate_limit.enforce_login_limits(request, username)

    try:
        row = await auth_db.get_user(username)
    except DatabaseUnavailable as exc:
        logger.error("login_db_unavailable", error=str(exc)[:160])
        raise HTTPException(status_code=503, detail="login is temporarily unavailable, try again in a minute")

    stored = row["password_hash"] if row and row["is_active"] else None
    ok = await auth.verify_password_async(body.password, stored)
    if not ok or row is None:
        logger.info("login_failed", username=username[:40])
        raise HTTPException(status_code=401, detail="invalid username or password",
                            headers={"WWW-Authenticate": "Bearer"})

    try:
        token = auth.create_token(row["username"], row["role"])
    except auth.AuthNotConfigured:
        logger.error("auth_not_configured")
        raise HTTPException(status_code=503, detail="authentication is not configured on the server")
    logger.info("login_ok", username=row["username"])
    return LoginResponse(access_token=token, expires_in=auth.token_lifetime_seconds(),
                         username=row["username"], role=row["role"])


@router.get("/me")
async def me(user: auth.User = Depends(auth.current_user)) -> dict:
    return {"username": user.username, "role": user.role}
