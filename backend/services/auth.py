"""
services/auth.py
-----------------
Login security: password hashing, signed tokens, and the FastAPI dependencies that guard routes.

Two levels of access
  visitor  no token. Can search, ask questions (rate limited) and read recommendations.
  buyer    valid token with role "buyer". Can also run a scan and approve / modify / reject a recommendation.

DECISION: a small login of our own (Argon2 + signed JWT), not Clerk / Auth0 / Auth.js.
  Alternative: a hosted identity provider. Why not: one account, no sign-up flow, and no extra free-tier service whose
  limits and outages we would depend on. Trade-off: no password reset, no MFA, no social login, and no way to revoke one
  token early (a token is valid until it expires; rotating AUTH_SECRET revokes all of them).
  Next architectural step at scale: an identity provider speaking OIDC, short tokens plus refresh, per-seller accounts.

DECISION: Argon2id with LOW memory (19 MiB, t=2, p=1). This is the OWASP-listed minimum profile for Argon2id.
  The default (64 MiB) is fine on a laptop, but the API runs in a 512 MB container that already holds the embedding
  model. Trade-off: less resistance to GPU cracking of a stolen hash than the 64 MiB default; with one account and a
  long password that is acceptable, and it is stated here rather than hidden.

DECISION: stateless token, no database lookup per request. Cold start on a free database would otherwise add a query
  to every protected call. Trade-off: a disabled user keeps access until the token expires (AUTH_TOKEN_HOURS, default 8).
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from typing import Optional

import jwt
import structlog
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import Depends, HTTPException, Request

logger = structlog.get_logger(__name__)

ISSUER = "dri-agent"
ALGORITHM = "HS256"
ROLE_BUYER = "buyer"
MIN_SECRET_LENGTH = 32
MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 256  # bounds the work an attacker can make us hash

_hasher = PasswordHasher(time_cost=2, memory_cost=19456, parallelism=1)
_dummy_hash: Optional[str] = None


@dataclass(frozen=True)
class User:
    username: str
    role: str


class AuthNotConfigured(RuntimeError):
    """AUTH_SECRET is missing or too short. Protected routes then refuse everyone (fail closed)."""


# ── passwords ──────────────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"password must be at least {MIN_PASSWORD_LENGTH} characters")
    if len(password) > MAX_PASSWORD_LENGTH:
        raise ValueError(f"password must be at most {MAX_PASSWORD_LENGTH} characters")
    return _hasher.hash(password)


def verify_password(password: str, stored_hash: Optional[str]) -> bool:
    """
    Constant-ish time for unknown users: with no stored hash we still verify against a throwaway hash, so response time
    does not reveal whether a username exists.
    """
    global _dummy_hash
    if stored_hash is None:
        if _dummy_hash is None:
            _dummy_hash = _hasher.hash("not-a-real-password-for-timing-only")
        stored_hash = _dummy_hash
        try:
            _hasher.verify(stored_hash, password)
        except (VerificationError, InvalidHashError):
            pass
        return False
    try:
        return _hasher.verify(stored_hash, password)
    except (VerificationError, InvalidHashError):
        return False


async def verify_password_async(password: str, stored_hash: Optional[str]) -> bool:
    """Argon2 is CPU-bound (hundreds of ms on a 0.1 CPU container): run it off the event loop."""
    return await asyncio.to_thread(verify_password, password, stored_hash)


# ── tokens ─────────────────────────────────────────────────────────────────────

def token_lifetime_seconds() -> int:
    try:
        hours = float(os.getenv("AUTH_TOKEN_HOURS", "8"))
    except ValueError:
        hours = 8.0
    return max(60, int(hours * 3600))


def _secret() -> str:
    secret = os.getenv("AUTH_SECRET", "")
    if len(secret) < MIN_SECRET_LENGTH:
        raise AuthNotConfigured("AUTH_SECRET is not set or shorter than 32 characters")
    return secret


def create_token(username: str, role: str = ROLE_BUYER, *, lifetime_seconds: Optional[int] = None,
                 now: Optional[float] = None) -> str:
    issued = int(now if now is not None else time.time())
    life = lifetime_seconds if lifetime_seconds is not None else token_lifetime_seconds()
    claims = {"sub": username, "role": role, "iat": issued, "exp": issued + life, "iss": ISSUER}
    return jwt.encode(claims, _secret(), algorithm=ALGORITHM)


def decode_token(token: str) -> User:
    """Raises jwt.PyJWTError for any bad token (expired, tampered, wrong algorithm, missing claims)."""
    claims = jwt.decode(token, _secret(), algorithms=[ALGORITHM], issuer=ISSUER,
                        options={"require": ["exp", "iat", "sub", "iss"]})
    return User(username=str(claims["sub"]), role=str(claims.get("role", "")))


# ── FastAPI dependencies ───────────────────────────────────────────────────────

def _bearer(request: Request) -> Optional[str]:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" and token.strip() else None


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"})


async def current_user(request: Request) -> User:
    token = _bearer(request)
    if token is None:
        raise _unauthorized("authentication required")
    try:
        return decode_token(token)
    except AuthNotConfigured:
        logger.error("auth_not_configured")
        raise HTTPException(status_code=503, detail="authentication is not configured on the server")
    except jwt.ExpiredSignatureError:
        raise _unauthorized("token expired, log in again")
    except jwt.PyJWTError:
        raise _unauthorized("invalid token")


async def optional_user(request: Request) -> Optional[User]:
    """A visitor is fine; a bad or expired token is treated as a visitor, not as an error."""
    if _bearer(request) is None:
        return None
    try:
        return await current_user(request)
    except HTTPException:
        return None


async def require_buyer(user: User = Depends(current_user)) -> User:
    if user.role != ROLE_BUYER:
        raise HTTPException(status_code=403, detail="this action needs the buyer role")
    return user
