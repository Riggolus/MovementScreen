"""Postgres: connecting, creating the tables and loading the exercise library.

Plain Postgres only, so it can move from Neon to any other host.
"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import asyncpg

log = logging.getLogger("movementscreen.db")
MIGRATIONS = Path(__file__).parent / "migrations"
LIBRARY = Path(__file__).parent.parent / "static" / "exercises" / "library"
DRAFTS = Path(__file__).parent / "drafts"
_LOCK = 8401  # any fixed number, so two servers starting together take turns


def clean_dsn(dsn: str) -> str:
    """Neon's address includes channel_binding, which asyncpg would send on as an unknown setting."""
    parts = urlsplit(dsn.strip())
    query = [(k, v) for k, v in parse_qsl(parts.query) if k != "channel_binding"]
    return urlunsplit(parts._replace(query=urlencode(query)))


async def _prepare_connection(conn: asyncpg.Connection) -> None:
    await conn.set_type_codec("jsonb", schema="pg_catalog", encoder=json.dumps, decoder=json.loads)


async def migrate(conn: asyncpg.Connection) -> None:
    """Run each numbered file once, in order."""
    await conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (name TEXT PRIMARY KEY, run_at TIMESTAMPTZ NOT NULL DEFAULT now())")
    done = {r["name"] for r in await conn.fetch("SELECT name FROM schema_migrations")}
    for file in sorted(MIGRATIONS.glob("*.sql")):
        if file.name not in done:
            await conn.execute(file.read_text(encoding="utf-8"))
            await conn.execute("INSERT INTO schema_migrations (name) VALUES ($1)", file.name)
            log.info("Ran %s", file.name)


async def load_library(conn: asyncpg.Connection, folder: Path = LIBRARY) -> None:
    """Copy the exercise files in. Older versions are kept, and only listed exercises are offered."""
    listed = json.loads((folder / "index.json").read_text(encoding="utf-8"))["exercises"]
    rows = [(e["id"], e["version"], i, json.loads((folder / f"{e['id']}.json").read_text(encoding="utf-8"))) for i, e in enumerate(listed)]
    # Ones approved in the app stay, unless a file has taken over the same exercise
    await conn.execute("UPDATE exercises SET position = NULL WHERE position IS NOT NULL AND (source = 'file' OR id = ANY($1::text[]))", [r[0] for r in rows])
    await conn.executemany(
        """INSERT INTO exercises (id, version, position, content) VALUES ($1, $2, $3, $4)
           ON CONFLICT (id, version) DO UPDATE SET position = EXCLUDED.position, content = EXCLUDED.content, source = 'file'""",
        rows,
    )


async def load_drafts(conn: asyncpg.Connection, folder: Path = DRAFTS) -> None:
    """Offer new drafts to the coach. One they have changed or decided on is left alone."""
    rows = []
    for batch, file in enumerate(sorted(folder.glob("batch-*.json")), 1):
        drafts = json.loads(file.read_text(encoding="utf-8"))["drafts"]
        rows += [(d["exercise"]["id"], batch * 1000 + i, d["like"], d["exercise"]) for i, d in enumerate(drafts)]
    await conn.executemany(
        """INSERT INTO exercise_drafts AS d (id, position, based_on, content) VALUES ($1, $2, $3, $4)
           ON CONFLICT (id) DO UPDATE SET position = EXCLUDED.position, based_on = EXCLUDED.based_on, content = EXCLUDED.content, updated_at = now()
           WHERE d.status = 'draft' AND NOT d.edited AND (d.position, d.content) IS DISTINCT FROM (EXCLUDED.position, EXCLUDED.content)""",
        rows,
    )
    # One that was dropped from the files goes too, unless the coach has done something with it
    await conn.execute(
        """DELETE FROM exercise_drafts d WHERE status = 'draft' AND NOT edited AND id <> ALL($1::text[])
           AND NOT EXISTS (SELECT 1 FROM exercise_notes n WHERE n.exercise = d.id)""", [r[0] for r in rows])


class Database:
    """Connects when first needed, so the site still starts while the database is asleep or unreachable."""

    def __init__(self, dsn: str | None):
        self._dsn = clean_dsn(dsn) if dsn else None
        self._pool: asyncpg.Pool | None = None
        self._starting = asyncio.Lock()

    @property
    def configured(self) -> bool:
        return self._dsn is not None

    async def pool(self) -> asyncpg.Pool:
        if self._pool:
            return self._pool
        if not self._dsn:
            raise ConnectionError("No database is set up")
        async with self._starting:
            if not self._pool:
                # Neon closes idle connections, and its pooler doesn't keep prepared statements
                pool = await asyncpg.create_pool(self._dsn, min_size=0, max_size=5, timeout=15, command_timeout=20,
                                                 max_inactive_connection_lifetime=60, statement_cache_size=0, init=_prepare_connection)
                try:
                    async with pool.acquire() as conn, conn.transaction():
                        await conn.execute("SELECT pg_advisory_xact_lock($1)", _LOCK)
                        await migrate(conn)
                        await load_library(conn)
                        await load_drafts(conn)
                except BaseException:
                    pool.terminate()
                    raise
                self._pool = pool
        return self._pool

    async def close(self) -> None:
        if self._pool:
            await self._pool.close()
            self._pool = None
