"""Routes under /api. Reading is public. Everything under /api/admin needs the admin passphrase."""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
from typing import Annotated

import asyncpg
from fastapi import APIRouter, Depends, HTTPException, Path as PathParam, Request, Response

from backend.baselines import BadRecording, for_everyone, is_usable, read_recording
from backend.db import Database
from backend.drafts import BadDraft, with_changes

log = logging.getLogger("movementscreen.api")
MIN_PASSPHRASE = 20
MAX_BODY = 2_000_000
MAX_NOTE = 2000
KEEP_S = 60  # readers share an answer this long, so a busy day doesn't keep the free database awake
WRONG_WAIT_S = 1.0
REVIEWER = "Certified coach"
_LISTED = ("id", "version", "name", "summary", "coaching")


def create_api(db: Database, passphrase: str | None) -> APIRouter:
    router = APIRouter(prefix="/api")
    kept: dict[str, tuple[float, object]] = {}
    secret = passphrase.strip().encode() if passphrase and len(passphrase.strip()) >= MIN_PASSPHRASE else None
    if passphrase and not secret:
        log.error("ADMIN_PASSPHRASE is shorter than %s characters, so admin sign-in is off", MIN_PASSPHRASE)

    async def pool() -> asyncpg.Pool:
        try:
            return await db.pool()
        except (OSError, asyncpg.PostgresError, asyncpg.InterfaceError, asyncio.TimeoutError) as err:
            if db.configured:
                log.error("Database not available: %s", type(err).__name__)
            raise HTTPException(503, "The database isn't available right now.") from None

    async def shared(key: str, query):
        """A public answer. If the database fails, the last one is better than none."""
        now, last = time.monotonic(), kept.get(key)
        if last and now - last[0] < KEEP_S:
            return last[1]
        try:
            value = await query(await pool())
        except (HTTPException, OSError, asyncpg.PostgresError, asyncpg.InterfaceError, asyncio.TimeoutError) as err:
            if last:
                return last[1]
            raise err if isinstance(err, HTTPException) else HTTPException(503, "The database isn't available right now.") from None
        kept[key] = (now, value)
        return value

    # ── Public ────────────────────────────────────────────
    @router.get("/exercises")
    async def exercises(response: Response):
        async def query(p):
            rows = await p.fetch("SELECT content, source FROM exercises WHERE position IS NOT NULL ORDER BY position")
            # Before v107 the app's plan rules only knew the exercises in the files, so those versions leave these out
            return [{**{k: r["content"][k] for k in _LISTED}, **{k: r["content"]["planning"][k] for k in ("phase", "pattern")},
                     **({} if r["source"] == "file" else {"in_plans": False})} for r in rows]
        response.headers["Cache-Control"] = "no-cache"
        return {"exercises": await shared("exercises", query)}

    @router.get("/exercises/{exercise}")
    async def one_exercise(exercise: str, v: int, response: Response):
        if not 0 < v < 2**31:
            raise HTTPException(404, "No such exercise.")
        content = await (await pool()).fetchval("SELECT content FROM exercises WHERE id = $1 AND version = $2", exercise, v)
        if content is None:
            raise HTTPException(404, "No such exercise.")
        response.headers["Cache-Control"] = "no-cache"
        return content

    @router.get("/baselines")
    async def baselines(response: Response):
        async def query(p):
            rows = await p.fetch("SELECT version, record FROM baselines WHERE status = 'published' ORDER BY exercise")
            return [{"version": r["version"], "record": for_everyone(r["record"])} for r in rows]
        response.headers["Cache-Control"] = "no-cache"
        return {"baselines": await shared("baselines", query)}

    # ── Admin ─────────────────────────────────────────────
    async def admin_only(request: Request) -> None:
        if not secret:
            raise HTTPException(503, "Admin sign-in isn't set up on this server.")
        kind, _, given = request.headers.get("authorization", "").partition(" ")
        if kind.lower() != "bearer" or not hmac.compare_digest(given.strip().encode(), secret):
            await asyncio.sleep(WRONG_WAIT_S)
            raise HTTPException(401, "That passphrase isn't right.")

    admin = APIRouter(prefix="/admin", dependencies=[Depends(admin_only)])

    async def read_body(request: Request):
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY:
                raise HTTPException(413, "That is too big.")
        def refuse(_):
            raise ValueError
        try:
            return json.loads(body, parse_constant=refuse)
        except (ValueError, RecursionError):
            raise HTTPException(400, "That can't be read.") from None

    @admin.get("/check", status_code=204)
    async def check() -> None:
        return None

    @admin.get("/baselines/{exercise}")
    async def versions(exercise: str):
        rows = await (await pool()).fetch("SELECT version, status, created_at, published_at FROM baselines WHERE exercise = $1 ORDER BY version DESC", exercise)
        return {"versions": [dict(r) for r in rows]}

    @admin.get("/baselines/{exercise}/{version}")
    async def one_version(exercise: str, version: int):
        record = await (await pool()).fetchval("SELECT record FROM baselines WHERE exercise = $1 AND version = $2", exercise, version)
        if record is None:
            raise HTTPException(404, "No such version.")
        return record

    @admin.post("/baselines", status_code=201)
    async def save(request: Request):
        """Adds a draft. Sending the newest one again gives back the same version."""
        try:
            record = read_recording(await read_body(request))
        except BadRecording as err:
            raise HTTPException(422, f"This recording can't be used: {err}.") from None
        exercise = record["exercise"]
        async with (await pool()).acquire() as conn, conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext($1))", exercise)
            if not await conn.fetchval("SELECT EXISTS (SELECT 1 FROM exercises WHERE id = $1) OR EXISTS (SELECT 1 FROM exercise_drafts WHERE id = $1)", exercise):
                raise HTTPException(422, "This recording is for an unknown exercise.")
            last = await conn.fetchrow("SELECT version, record = $2::jsonb AS same FROM baselines WHERE exercise = $1 ORDER BY version DESC LIMIT 1", exercise, record)
            if last and last["same"]:
                return {"version": last["version"]}
            version = (last["version"] if last else 0) + 1
            await conn.execute("INSERT INTO baselines (exercise, version, record) VALUES ($1, $2, $3)", exercise, version, record)
        return {"version": version}

    async def retire(conn, exercise: str) -> bool:
        return (await conn.execute("UPDATE baselines SET status = 'retired' WHERE exercise = $1 AND status = 'published'", exercise)) != "UPDATE 0"

    async def make_public(conn, exercise: str, version: int) -> None:
        await conn.execute("SELECT pg_advisory_xact_lock(hashtext($1))", exercise)
        record = await conn.fetchval("SELECT record FROM baselines WHERE exercise = $1 AND version = $2", exercise, version)
        if record is None:
            raise HTTPException(404, "No such version.")
        if not is_usable(record):
            raise HTTPException(422, "This recording needs at least 3 good reps from one view.")
        await retire(conn, exercise)
        await conn.execute("UPDATE baselines SET status = 'published', published_at = now() WHERE exercise = $1 AND version = $2", exercise, version)

    @admin.post("/baselines/{exercise}/{version}/publish")
    async def publish(exercise: str, version: int):
        """Everyone gets this version. Also how to go back to an older one."""
        async with (await pool()).acquire() as conn, conn.transaction():
            if not await conn.fetchval("SELECT EXISTS (SELECT 1 FROM exercises WHERE id = $1 AND position IS NOT NULL)", exercise):
                raise HTTPException(409, "Approve the exercise first.")
            await make_public(conn, exercise, version)
        kept.pop("baselines", None)
        return {"version": version}

    @admin.post("/baselines/{exercise}/withdraw")
    async def withdraw(exercise: str):
        """Nobody is compared any more. Every version is kept."""
        async with (await pool()).acquire() as conn:
            changed = await retire(conn, exercise)
        kept.pop("baselines", None)
        return {"withdrawn": changed}

    # Exercises waiting for approval
    @admin.get("/drafts")
    async def drafts():
        rows = await (await pool()).fetch(
            """SELECT id, status, edited, content, EXISTS (SELECT 1 FROM baselines b WHERE b.exercise = d.id AND b.status = 'published') AS recorded,
                      (SELECT count(*) FROM exercise_notes n WHERE n.exercise = d.id AND n.answer IS NULL) AS notes
               FROM exercise_drafts d ORDER BY position""")
        return {"drafts": [{**{k: r[k] for k in ("id", "status", "edited", "recorded", "notes")}, **{k: r["content"][k] for k in ("name", "summary", "coaching")},
                            **{k: r["content"]["planning"][k] for k in ("pattern", "level")}} for r in rows]}

    @admin.get("/drafts/{exercise}")
    async def one_draft(exercise: str):
        p = await pool()
        row = await p.fetchrow("SELECT id, status, edited, note, based_on, content FROM exercise_drafts WHERE id = $1", exercise)
        if row is None:
            raise HTTPException(404, "No such draft.")
        version = await p.fetchval("SELECT max(version) FROM exercises WHERE id = $1 AND position IS NOT NULL", exercise)
        technique = await p.fetchval("SELECT max(version) FROM baselines WHERE exercise = $1", exercise)
        return {**dict(row), "offered_version": version, "technique": technique, "notes": await notes_on(p, exercise)}

    async def notes_on(conn, exercise: str) -> list[dict]:
        return [dict(r) for r in await conn.fetch("SELECT id, body, answer, created_at FROM exercise_notes WHERE exercise = $1 ORDER BY id", exercise)]

    @admin.post("/drafts/{exercise}/notes")
    async def add_note(exercise: str, request: Request):
        """What should change about it. It can be added whatever has been decided."""
        sent = await read_body(request)
        body = sent.get("body") if isinstance(sent, dict) else None
        if not isinstance(body, str) or not body.strip() or len(body) > MAX_NOTE or "\0" in body:
            raise HTTPException(422, f"A note needs 1 to {MAX_NOTE} characters.")
        p = await pool()
        if not await p.fetchval("SELECT EXISTS (SELECT 1 FROM exercise_drafts WHERE id = $1)", exercise):
            raise HTTPException(404, "No such draft.")
        await p.execute("INSERT INTO exercise_notes (exercise, body) VALUES ($1, $2)", exercise, body.strip())
        return {"notes": await notes_on(p, exercise)}

    @admin.post("/drafts/{exercise}/notes/{note}/remove")
    async def remove_note(exercise: str, note: Annotated[int, PathParam(ge=1, le=2**63 - 1)]):
        p = await pool()
        await p.execute("DELETE FROM exercise_notes WHERE id = $1 AND exercise = $2", note, exercise)
        return {"notes": await notes_on(p, exercise)}

    async def draft_in(conn, exercise: str, undecided: bool, otherwise: str) -> dict:
        """Locks it, so two decisions at the same moment take turns."""
        row = await conn.fetchrow("SELECT status, position, content FROM exercise_drafts WHERE id = $1 FOR UPDATE", exercise)
        if row is None:
            raise HTTPException(404, "No such draft.")
        if (row["status"] == "draft") != undecided:
            raise HTTPException(409, otherwise)
        return dict(row)

    DECIDED = "This one has already been approved or rejected. Move it back to drafts first."

    @admin.put("/drafts/{exercise}")
    async def change_draft(exercise: str, request: Request):
        sent = await read_body(request)
        async with (await pool()).acquire() as conn, conn.transaction():
            row = await draft_in(conn, exercise, True, DECIDED)
            try:
                content = with_changes(row["content"], sent)
            except BadDraft as err:
                raise HTTPException(422, f"This can't be saved: {err}.") from None
            if content != row["content"]:
                await conn.execute("UPDATE exercise_drafts SET content = $2, edited = true, updated_at = now() WHERE id = $1", exercise, content)
        return {"exercise": content}

    @admin.post("/drafts/{exercise}/approve")
    async def approve(exercise: str, request: Request):
        """Everyone can open it from now on. With a technique, that version is published in the same step."""
        sent = await read_body(request) if await request.body() else {}
        technique = sent.get("technique") if isinstance(sent, dict) else None
        if technique is not None and (isinstance(technique, bool) or not isinstance(technique, int) or not 0 < technique < 2**31):
            raise HTTPException(422, "That isn't a version.")
        async with (await pool()).acquire() as conn, conn.transaction():
            row = await draft_in(conn, exercise, True, DECIDED)
            if await conn.fetchval("SELECT EXISTS (SELECT 1 FROM exercises WHERE id = $1 AND source = 'file' AND position IS NOT NULL)", exercise):
                raise HTTPException(409, "The library already has this exercise.")
            version = 1 + (await conn.fetchval("SELECT max(version) FROM exercises WHERE id = $1", exercise) or 0)
            content = {**row["content"], "version": version, "review": {"status": "reviewed", "by": REVIEWER}}
            await conn.execute("INSERT INTO exercises (id, version, position, content, source) VALUES ($1, $2, $3, $4, 'admin')", exercise, version, row["position"], content)
            await conn.execute("UPDATE exercise_drafts SET status = 'approved', note = '', updated_at = now() WHERE id = $1", exercise)
            if technique is not None:
                await make_public(conn, exercise, technique)
        kept.pop("baselines", None)
        kept.pop("exercises", None)
        return {"version": version}

    @admin.post("/drafts/{exercise}/reject")
    async def reject(exercise: str, request: Request):
        sent = await read_body(request)
        note = sent.get("note", "") if isinstance(sent, dict) else None
        if not isinstance(note, str) or len(note) > 600:
            raise HTTPException(422, "The note must be 600 characters or fewer.")
        async with (await pool()).acquire() as conn, conn.transaction():
            await draft_in(conn, exercise, True, DECIDED)
            await conn.execute("UPDATE exercise_drafts SET status = 'rejected', note = $2, updated_at = now() WHERE id = $1", exercise, note.strip())
        return {"status": "rejected"}

    @admin.post("/drafts/{exercise}/reopen")
    async def reopen(exercise: str):
        """Back to a draft. If it was approved, it's no longer offered to anyone."""
        async with (await pool()).acquire() as conn, conn.transaction():
            await draft_in(conn, exercise, False, "This one is already a draft.")
            await conn.execute("UPDATE exercises SET position = NULL WHERE id = $1 AND source = 'admin'", exercise)
            await conn.execute("UPDATE exercise_drafts SET status = 'draft', updated_at = now() WHERE id = $1", exercise)
        kept.pop("exercises", None)
        return {"status": "draft"}

    @admin.get("/export")
    async def export(response: Response):
        rows = await (await pool()).fetch("SELECT exercise, version, status, created_at, published_at, record FROM baselines ORDER BY exercise, version")
        response.headers["Cache-Control"] = "no-store"
        return {"format": "movementscreen-baselines", "version": 1, "baselines": [dict(r) for r in rows]}

    router.include_router(admin)

    @router.api_route("/{rest:path}", methods=["GET", "POST"], include_in_schema=False)
    async def unknown(rest: str):
        raise HTTPException(404, "Not found.")

    return router
