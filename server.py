"""MovementScreen: the app's files, and the API behind it.

Settings come from the environment:
  DATABASE_URL      Postgres address. Without it the app still works, from its own files
  ADMIN_PASSPHRASE  at least 20 characters. Without it nobody can record or publish baselines
"""
import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api import create_api
from backend.db import Database

_STATIC = Path(__file__).parent / "static"
log = logging.getLogger("uvicorn.error")

db = Database(os.environ.get("DATABASE_URL") or None)


async def _wake_database() -> None:
    """Get the tables ready early, without holding up the site."""
    try:
        await db.pool()
        log.info("Database ready")
    except Exception as err:  # the next request tries again
        log.error("Database not ready: %s", type(err).__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    waking = asyncio.create_task(_wake_database()) if db.configured else None
    yield
    if waking:
        waking.cancel()
    await db.close()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

# Other sites may read the public parts, but not use the admin ones: those need POST or an extra header
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
)

app.include_router(create_api(db, os.environ.get("ADMIN_PASSPHRASE")))
app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(_STATIC / "index.html"))


@app.get("/manifest.json")
async def manifest():
    return FileResponse(str(_STATIC / "manifest.json"), media_type="application/manifest+json")


@app.get("/sw.js")
async def service_worker():
    return FileResponse(str(_STATIC / "sw.js"), media_type="application/javascript")


@app.get("/{full_path:path}")
async def spa_fallback(full_path: str):
    return FileResponse(str(_STATIC / "index.html"))
