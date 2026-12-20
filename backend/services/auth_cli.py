"""
services/auth_cli.py
---------------------
Create the buyer account or change its password. The password is typed at a hidden prompt, never passed on the command
line (it would end up in shell history).

  docker compose exec api python -m services.auth_cli create-buyer dulasi
  docker compose exec api python -m services.auth_cli set-password dulasi

Uses DATABASE_URL, so the same command works against Neon when that variable points there.
"""

from __future__ import annotations

import asyncio
import getpass
import sys

from services import auth, auth_db


def _ask_password() -> str:
    first = getpass.getpass("Password (min 12 characters): ")
    if first != getpass.getpass("Repeat password: "):
        raise SystemExit("passwords do not match, nothing changed")
    return first


async def _create(username: str, password: str) -> None:
    await auth_db.create_user(username, auth.hash_password(password), auth.ROLE_BUYER)


async def _set(username: str, password: str) -> bool:
    return await auth_db.set_password_hash(username, auth.hash_password(password))


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] not in ("create-buyer", "set-password"):
        print(__doc__)
        return 2
    command, username = argv[0], argv[1].strip().lower()
    try:
        password = _ask_password()
        if command == "create-buyer":
            asyncio.run(_create(username, password))
            print(f"created buyer '{username}'")
        else:
            if not asyncio.run(_set(username, password)):
                print(f"no user '{username}'")
                return 1
            print(f"password changed for '{username}'")
    except ValueError as exc:
        print(f"error: {exc}")
        return 1
    except Exception as exc:  # database unreachable, missing table, ...
        print(f"error: {type(exc).__name__}: {str(exc)[:200]}")
        print("Is DATABASE_URL set and has 'alembic upgrade head' been run?")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
