"""The API against a real Postgres. Set TEST_DATABASE_URL to an empty, throwaway database."""
import asyncio
import copy
import re
import json
import os
from pathlib import Path

import pytest

pytest.importorskip("asyncpg")
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import api as api_module
from backend import baselines
from backend.baselines import BadRecording, for_everyone, is_usable, read_recording
from backend.db import Database, clean_dsn

LIBRARY = Path(__file__).parent.parent / "static" / "exercises" / "library"
PASS = "a long passphrase for tests"
AUTH = {"Authorization": f"Bearer {PASS}"}


def recording(lean=40, use=True):
    rep = {"depth": 95, "seconds": 2, "start": 100, "bottom": 900, "end": 1900, "use": use, "faults": ["chest-down"],
           "down": {"trunk_lean": [20, None, lean]}, "up": {"trunk_lean": [20, 30, lean]}}
    return {"version": 1, "exercise": "squat", "recorded_at": "2026-12-29T10:00:00.000Z", "active": True, "lean_allowance": 0,
            "margins": {k: 1 for k in ("trunk_lean", "heel_rise", "knee_cave", "knee_outside", "hip_shift", "side_lean")},
            "views": {"lateral": {"measure": "knee_bend", "from": 35, "step": 8, "side": "left", "reps": [copy.deepcopy(rep) for _ in range(3)],
                                  "replay": {"aspect": 0.75, "mirrored": True, "t": "AAAA", "xy": "AAAA", "vis": "AA=="}}}}


# ── Checking a recording ──────────────────────────────────
def test_a_good_recording_is_kept_and_the_replay_is_not_shared():
    record = read_recording({**recording(), "extra": "<script>"})
    assert "extra" not in record and "active" not in record
    shared = for_everyone(record)
    assert "replay" not in shared["views"]["lateral"] and "replay" in record["views"]["lateral"]
    assert is_usable(record) and not is_usable(read_recording(recording(use=False)))


@pytest.mark.parametrize("change", [
    lambda r: r.update(version=2), lambda r: r.update(exercise="../x"), lambda r: r.update(recorded_at="soon"), lambda r: r.update(margins={}),
    lambda r: r["margins"].update(trunk_lean=-1), lambda r: r["margins"].update(trunk_lean=float("nan")), lambda r: r["margins"].update(trunk_lean=True),
    lambda r: r.update(views={}), lambda r: r["views"].update(back={}), lambda r: r["views"]["lateral"].update(step=1), lambda r: r["views"]["lateral"].update(measure=["x"]),
    lambda r: r["views"]["lateral"].update(reps=[]), lambda r: r["views"]["lateral"]["reps"][0]["down"].update(x=[1]),
    lambda r: r["views"]["lateral"]["reps"][0]["down"].update(trunk_lean=["<b>"]), lambda r: r["views"]["lateral"]["reps"][0].update(faults=["<b>"]),
    lambda r: r["views"]["lateral"]["replay"].update(t="<b>"),
])
def test_a_damaged_recording_is_refused(change):
    bad = recording()
    change(bad)
    with pytest.raises(BadRecording):
        read_recording(bad)


def test_a_row_is_accepted_and_older_recordings_still_are():
    row = recording()
    view = row["views"]["lateral"]
    row["exercise"] = "single-arm-row"
    row["margins"].update(trunk_rise=10, pull_height=0.15)
    view.update({"measure": "arm_pull", "from": 0.45, "step": 0.1})
    for rep in view["reps"]:
        rep.update(down={"trunk_rise": [0, 1]}, up={"trunk_rise": [None, 1]})
    row["views"] = {"lateral": view}
    kept = read_recording(row)
    assert kept["margins"]["pull_height"] == 0.15 and kept["views"]["lateral"]["measure"] == "arm_pull"
    assert "pull_height" not in read_recording(recording())["margins"]


def test_the_server_knows_every_measure_the_app_records():
    app = (Path(__file__).parent.parent / "static" / "reference" / "reference.js").read_text(encoding="utf-8")
    steps = dict(re.findall(r"(\w+): ([\d.]+)", re.search(r"const STEP = \{(.*?)\}", app).group(1)))
    assert {k: float(v) for k, v in steps.items()} == baselines.STEP
    families = re.findall(r"^  (\w+): +\{ label: .*?measures: \[(.*?)\] \},?$", app, re.M)
    assert {name for name, _ in families} == set(baselines.FAMILIES)
    # How far a rep goes is stored as its depth, not as one of these
    measures = {m for name, listed in families if name not in ("pull_height", "press_height") for m in re.findall(r"'(\w+)'", listed)}
    assert measures == baselines.MEASURES


def test_neon_addresses_are_understood():
    assert clean_dsn("postgresql://u:p%40@h/db?sslmode=require&channel_binding=require\n") == "postgresql://u:p%40@h/db?sslmode=require"


# ── Without a database ────────────────────────────────────
def app_with(dsn, passphrase=PASS):
    app = FastAPI()
    app.include_router(api_module.create_api(Database(dsn), passphrase))
    return app


def test_without_a_database_it_says_so(monkeypatch):
    monkeypatch.setattr(api_module, "WRONG_WAIT_S", 0)
    with TestClient(app_with(None)) as c:
        assert [c.get(f"/api/{p}").status_code for p in ("exercises", "baselines", "exercises/squat?v=7", "nothing")] == [503, 503, 503, 404]
    for short in (None, "", "short"):
        with TestClient(app_with(None, short)) as c:
            assert c.get("/api/admin/check", headers={"Authorization": f"Bearer {short}"}).status_code == 503


# ── With one ──────────────────────────────────────────────
@pytest.fixture
def client(monkeypatch):
    dsn = os.environ.get("TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("TEST_DATABASE_URL is not set")
    monkeypatch.setattr(api_module, "WRONG_WAIT_S", 0)

    async def wipe():
        import asyncpg
        conn = await asyncpg.connect(dsn)
        await conn.execute("DROP TABLE IF EXISTS baselines, exercises, schema_migrations")
        await conn.close()
    asyncio.run(wipe())
    with TestClient(app_with(dsn)) as c:
        yield c


def test_the_library_is_the_same_as_the_files(client):
    index = json.loads((LIBRARY / "index.json").read_text(encoding="utf-8"))
    assert client.get("/api/exercises").json() == index
    for e in index["exercises"][:3]:
        assert client.get(f"/api/exercises/{e['id']}?v={e['version']}").json() == json.loads((LIBRARY / f"{e['id']}.json").read_text(encoding="utf-8"))
    assert client.get("/api/exercises/squat?v=999").status_code == client.get("/api/exercises/squat?v=99999999999").status_code == 404


def test_only_the_admin_gets_in(client):
    paths = [("GET", "check"), ("GET", "export"), ("GET", "baselines/squat"), ("GET", "baselines/squat/1"), ("POST", "baselines"), ("POST", "baselines/squat/1/publish"), ("POST", "baselines/squat/withdraw")]
    for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": PASS}, {"Authorization": "Bearer "}):
        assert {client.request(m, f"/api/admin/{p}", headers=headers, json=recording()).status_code for m, p in paths} == {401}
    assert client.get("/api/admin/check", headers=AUTH).status_code == 204


def test_publishing_replacing_and_going_back(client):
    def published():
        return [(b["version"], b["record"]["views"]["lateral"]["reps"][0]["down"]["trunk_lean"][2]) for b in client.get("/api/baselines").json()["baselines"]]
    def save(r):
        return client.post("/api/admin/baselines", json=r, headers=AUTH)
    def statuses():
        return [v["status"] for v in client.get("/api/admin/baselines/squat", headers=AUTH).json()["versions"]]
    publish = lambda v: client.post(f"/api/admin/baselines/squat/{v}/publish", headers=AUTH)

    assert save(recording()).json() == {"version": 1} and published() == [], "a draft isn't shared"
    assert save(recording()).json() == {"version": 1}, "sending it twice adds nothing"
    assert publish(1).status_code == 200 and published() == [(1, 40)]
    assert "replay" not in client.get("/api/baselines").text and "replay" in client.get("/api/admin/baselines/squat/1", headers=AUTH).text
    assert save(recording(45)).json() == {"version": 2} and published() == [(1, 40)]
    assert publish(2).status_code == 200 and published() == [(2, 45)] and statuses() == ["published", "retired"]
    assert publish(1).status_code == 200 and published() == [(1, 40)] and statuses() == ["retired", "published"]
    assert len(client.get("/api/admin/export", headers=AUTH).json()["baselines"]) == 2
    assert client.post("/api/admin/baselines/squat/withdraw", headers=AUTH).json() == {"withdrawn": True} and published() == []
    assert publish(9).status_code == 404
    assert save(recording(use=False)).json() == {"version": 3} and publish(3).status_code == 422


def test_bad_uploads_are_refused(client):
    post = lambda **how: client.post("/api/admin/baselines", headers=AUTH, **how).status_code
    assert [post(content=b"{"), post(content=b'{"a": NaN}'), post(content=b"[" * 100000), post(json={}), post(json={**recording(), "exercise": "moonwalk"}), post(content=b" " * 2_000_001)] == [400, 400, 400, 422, 422, 413]


def test_starting_again_keeps_what_is_there(client):
    client.post("/api/admin/baselines", json=recording(), headers=AUTH)
    with TestClient(app_with(os.environ["TEST_DATABASE_URL"])) as again:
        assert len(again.get("/api/admin/baselines/squat", headers=AUTH).json()["versions"]) == 1
        assert len(again.get("/api/exercises").json()["exercises"]) == 38
