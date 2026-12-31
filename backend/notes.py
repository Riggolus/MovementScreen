"""The coach's notes on new exercises, for whoever is changing them.

  python -m backend.notes                      the ones waiting
  python -m backend.notes answer 12 "Done: …"  what was done about one. The coach sees it in the app

Uses the database in DATABASE_URL. The exercises themselves are changed in scripts/drafts.
"""
from __future__ import annotations

import asyncio
import os
import sys

import asyncpg

from backend.db import clean_dsn

WAITING = """SELECT n.id, n.exercise, n.body, n.created_at, d.status, d.edited FROM exercise_notes n JOIN exercise_drafts d ON d.id = n.exercise
             WHERE n.answer IS NULL ORDER BY d.position, n.id"""


async def waiting(conn: asyncpg.Connection) -> list[str]:
    return [f"#{r['id']} {r['exercise']} ({r['status']}{', edited in the app' if r['edited'] else ''}, {r['created_at']:%d %b %Y})\n{r['body']}\n"
            for r in await conn.fetch(WAITING)]


async def answer(conn: asyncpg.Connection, note: int, text: str) -> bool:
    if not text.strip():
        raise ValueError("Say what was done")
    return bool(await conn.fetchval("UPDATE exercise_notes SET answer = $2, answered_at = now() WHERE id = $1 RETURNING id", note, text.strip()))


async def main(args: list[str]) -> int:
    if not os.environ.get("DATABASE_URL"):
        print("DATABASE_URL is not set.")
        return 1
    if args and (args[0] != "answer" or len(args) != 3 or not args[1].isdigit()):
        print(__doc__)
        return 1
    conn = await asyncpg.connect(clean_dsn(os.environ["DATABASE_URL"]), timeout=30, statement_cache_size=0)
    try:
        if args:
            done = await answer(conn, int(args[1]), args[2])
            print("Answered." if done else "No such note.")
            return 0 if done else 1
        print("\n".join(await waiting(conn)) or "No notes are waiting.")
        return 0
    finally:
        await conn.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main(sys.argv[1:])))
