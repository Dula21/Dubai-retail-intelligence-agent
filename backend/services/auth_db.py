"""
services/auth_db.py
--------------------
The `users` table and its three queries. Kept apart from services/auth.py (hashing, tokens) so Alembic can import the
table without importing FastAPI. The table is registered on the SAME metadata object as the reorder tables, so
`alembic revision --autogenerate` sees one schema.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import sqlalchemy as sa

from services.reorder_db import DatabaseUnavailable, get_engine, metadata  # top-level `services`, as everywhere else

users = sa.Table(
    "users", metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("username", sa.String(80), nullable=False, unique=True),
    sa.Column("password_hash", sa.String(255), nullable=False),
    sa.Column("role", sa.String(16), nullable=False, server_default="buyer"),
    sa.Column("is_active", sa.Boolean, nullable=False, server_default=sa.true()),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
)


def _wrap(exc: Exception) -> DatabaseUnavailable:
    return DatabaseUnavailable(f"{type(exc).__name__}: {str(exc)[:200]}")


async def get_user(username: str) -> Optional[dict]:
    try:
        async with get_engine().connect() as conn:
            row = (await conn.execute(sa.select(users).where(users.c.username == username))).mappings().first()
        return dict(row) if row else None
    except DatabaseUnavailable:
        raise
    except (sa.exc.SQLAlchemyError, OSError) as exc:
        raise _wrap(exc) from exc


async def create_user(username: str, password_hash: str, role: str = "buyer") -> None:
    """Raises ValueError if the username is taken."""
    try:
        async with get_engine().begin() as conn:
            await conn.execute(users.insert().values(
                username=username, password_hash=password_hash, role=role, is_active=True,
                created_at=datetime.now(timezone.utc)))
    except sa.exc.IntegrityError as exc:
        raise ValueError(f"user '{username}' already exists") from exc
    except DatabaseUnavailable:
        raise
    except (sa.exc.SQLAlchemyError, OSError) as exc:
        raise _wrap(exc) from exc


async def set_password_hash(username: str, password_hash: str) -> bool:
    """Returns False if there is no such user."""
    try:
        async with get_engine().begin() as conn:
            result = await conn.execute(
                users.update().where(users.c.username == username).values(password_hash=password_hash))
        return result.rowcount > 0
    except DatabaseUnavailable:
        raise
    except (sa.exc.SQLAlchemyError, OSError) as exc:
        raise _wrap(exc) from exc
