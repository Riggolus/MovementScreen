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
from backend import notes as note_tool
from backend.baselines import BadRecording, for_everyone, is_usable, read_recording
from backend.db import DRAFTS, Database, clean_dsn
from backend.drafts import BadDraft, with_changes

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


def demo():
    pose = {"head": [0, -160], "trunk": [[0, -90], [0, -140]], **{k: [[0, -140]] * 3 for k in ("nearArm", "farArm")}, **{k: [[0, -90]] * 4 for k in ("nearLeg", "farLeg")}}
    return {"seconds": 3.5, "poses": [pose] * 4, "wide": [{"nearArm": [16, 20, 19], "farArm": [-16, -20, -19], "nearLeg": [9, 12, 13, 17], "farLeg": [-9, -12, -13, -17]}] * 4, "hold": [{"kind": "trap bar", "at": "hands"}]}


# ── Checking a recording ──────────────────────────────────
def test_a_good_recording_is_kept_and_the_replay_is_not_shared():
    record = read_recording({**recording(), "more": "<script>"})
    assert "more" not in record and "active" not in record
    shared = for_everyone(record)
    assert "replay" not in shared["views"]["lateral"] and "replay" in record["views"]["lateral"]
    assert is_usable(record) and not is_usable(read_recording(recording(use=False)))


@pytest.mark.parametrize("change", [
    lambda r: r.update(version=2), lambda r: r.update(exercise="../x"), lambda r: r.update(recorded_at="soon"), lambda r: r.update(margins={}),
    lambda r: r["margins"].update(trunk_lean=-1), lambda r: r["margins"].update(trunk_lean=float("nan")), lambda r: r["margins"].update(trunk_lean=True),
    lambda r: r.update(views={}), lambda r: r["views"].update(back={}), lambda r: r["views"]["lateral"].update(step=1), lambda r: r["views"]["lateral"].update(measure=["x"]),
    lambda r: r["views"]["lateral"].update(reps=[]), lambda r: r["views"]["lateral"]["reps"][0]["down"].update(x=[1]),
    lambda r: r["views"]["lateral"]["reps"][0]["down"].update(trunk_lean=["<b>"]), lambda r: r["views"]["lateral"]["reps"][0].update(faults=["<b>"]),
    lambda r: r["views"]["lateral"]["replay"].update(t="<b>"), lambda r: r.update(extra={"view": "back"}), lambda r: r.update(demo={}), lambda r: r.update(demo={**demo(), "wide": []}),
    lambda r: r.update(demo={**demo(), "poses": [{"head": [0, "<b>"]}] * 4}), lambda r: r.update(demo={**demo(), "hold": [{"kind": "<b>", "at": "hands"}]}),
])
def test_a_damaged_recording_is_refused(change):
    bad = recording()
    change(bad)
    with pytest.raises(BadRecording):
        read_recording(bad)


def test_a_demo_is_kept_and_only_its_known_parts():
    kept = read_recording({**recording(), "demo": {**demo(), "x": 1}})
    assert kept["demo"] == demo() and read_recording({**recording(), "demo": None})["demo"] is None and "demo" not in read_recording(recording())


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
    steps = dict(re.findall(r"(\w+): ([\d.]+)", re.search(r"const STEP = \{(.*?)\}", app, re.S).group(1)))
    assert {k: float(v) for k, v in steps.items()} == baselines.STEP
    families = re.findall(r"^  (\w+): +\{ label: .*?measures: \[(.*?)\] \},?$", app, re.M)
    assert {name for name, _ in families} == set(baselines.FAMILIES)
    # How far a rep goes is stored as its depth, not as one of these
    measures = {m for name, listed in families if name not in ("pull_height", "press_height") for m in re.findall(r"'(\w+)'", listed)}
    assert measures == baselines.MEASURES


def test_neon_addresses_are_understood():
    assert clean_dsn("postgresql://u:p%40@h/db?sslmode=require&channel_binding=require\n") == "postgresql://u:p%40@h/db?sslmode=require"


# ── Changing a draft ──────────────────────────────────────
WRITTEN = [d["exercise"] for f in sorted(DRAFTS.glob("*.json")) for d in json.loads(f.read_text(encoding="utf-8"))["drafts"]]


def written(exercise):
    return copy.deepcopy(next(e for e in WRITTEN if e["id"] == exercise))


def test_only_the_coachs_parts_of_a_draft_change():
    assert all(with_changes(e, copy.deepcopy(e)) == e for e in WRITTEN)
    sent = written("bent-over-row")
    sent.update(name=" Row ", id="squat", version=9, review={"status": "reviewed", "by": "x"}, extra=1)
    sent["tracking"]["reps"] = {}
    sent["guide"]["demo"] = {"scene": "<b>"}
    sent["tracking"]["faults"][3].update(under=0.8, id="x", measure="x")
    new, old = with_changes(written("bent-over-row"), sent), written("bent-over-row")
    old["name"] = "Row"
    old["tracking"]["faults"][3]["under"] = 0.8
    assert new == old


@pytest.mark.parametrize("change", [
    lambda e: e.update(name=""), lambda e: e.update(name=5), lambda e: e.update(summary="x" * 201), lambda e: e.pop("planning"), lambda e: e["planning"].update(level=4),
    lambda e: e["planning"].update(level=True), lambda e: e["planning"].update(avoid_with_pain=["Ego"]), lambda e: e["planning"].update(avoid_with_pain=[["Knee"]]), lambda e: e["guide"].update(steps=[]), lambda e: e["guide"].update(steps=["a", None]),
    lambda e: e["dose"].update(reps=0), lambda e: e["dose"].update(rest_s=1e9), lambda e: e["tracking"].update(faults=[]), lambda e: e["tracking"]["faults"].__setitem__(0, 1),
    lambda e: e["tracking"]["faults"][3].update(under="0.8"), lambda e: e["tracking"]["faults"][3].update(under=float("inf")),
])
def test_a_damaged_draft_is_refused(change):
    sent = written("bent-over-row")
    change(sent)
    with pytest.raises(BadDraft):
        with_changes(written("bent-over-row"), sent)
    with pytest.raises(BadDraft):
        with_changes(written("bent-over-row"), [])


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
        await conn.execute("DROP TABLE IF EXISTS exercise_notes, baselines, exercises, exercise_drafts, schema_migrations")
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
    paths = [("GET", "check"), ("GET", "export"), ("GET", "baselines/squat"), ("GET", "baselines/squat/1"), ("POST", "baselines"), ("POST", "baselines/squat/1/publish"), ("POST", "baselines/squat/withdraw"),
             ("GET", "drafts"), ("GET", "drafts/wall-sit"), ("POST", "drafts/wall-sit/notes"), ("POST", "drafts/wall-sit/notes/1/remove"), ("PUT", "drafts/wall-sit"), ("POST", "drafts/wall-sit/approve"), ("POST", "drafts/wall-sit/reject"), ("POST", "drafts/wall-sit/reopen")]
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


# ── Drafts ────────────────────────────────────────────────
def admin(c, method, path, **how):
    return c.request(method, f"/api/admin/{path}", headers=AUTH, **how)


def listed(c):
    return {e["id"]: e for e in c.get("/api/exercises").json()["exercises"]}


def test_a_draft_reaches_users_only_once_approved(client):
    drafts = admin(client, "GET", "drafts").json()["drafts"]
    assert [d["id"] for d in drafts] == [e["id"] for e in WRITTEN] and {d["status"] for d in drafts} == {"draft"}
    assert "wall-sit" not in listed(client) and client.get("/api/exercises/wall-sit?v=1").status_code == 404
    assert admin(client, "POST", "drafts/wall-sit/approve").json() == {"version": 1}
    assert listed(client)["wall-sit"]["in_plans"] is False and "in_plans" not in listed(client)["squat"]
    assert list(listed(client))[-1] == "wall-sit"
    content = client.get("/api/exercises/wall-sit?v=1").json()
    assert content == {**written("wall-sit"), "review": {"status": "reviewed", "by": "Certified coach"}}
    assert admin(client, "GET", "drafts/wall-sit").json()["offered_version"] == 1
    assert [admin(client, m, f"drafts/{p}", json={}).status_code for m, p in (("POST", "wall-sit/approve"), ("POST", "wall-sit/reject"), ("PUT", "wall-sit"), ("POST", "sumo-squat/reopen"))] == [409] * 4
    assert [admin(client, m, f"drafts/{p}", json={}).status_code for m, p in (("GET", "x"), ("PUT", "x"), ("POST", "x/approve"), ("POST", "x/reject"), ("POST", "x/reopen"))] == [404] * 5


def test_notes_are_kept_answered_and_never_shared(client):
    def notes(): return admin(client, "GET", "drafts/wall-sit").json()["notes"]
    def waiting(): return {d["id"]: d["notes"] for d in admin(client, "GET", "drafts").json()["drafts"] if d["notes"]}
    assert notes() == [] and waiting() == {}
    added = admin(client, "POST", "drafts/wall-sit/notes", json={"body": " Same as the <b>squat</b>\nMake it a hold "})
    assert added.status_code == 200 and added.json()["notes"] == notes() and notes()[0]["body"] == "Same as the <b>squat</b>\nMake it a hold"
    admin(client, "POST", "drafts/wall-sit/notes", json={"body": "Second"})
    assert waiting() == {"wall-sit": 2} and [n["answer"] for n in notes()] == [None, None]
    assert [admin(client, "POST", "drafts/wall-sit/notes", json=j).status_code for j in ({}, {"body": " "}, {"body": 5}, {"body": "a" * 2001}, {"body": "a\0"}, [])] == [422] * 6
    assert admin(client, "POST", "drafts/x/notes", json={"body": "a"}).status_code == 404
    first, second = (n["id"] for n in notes())

    async def reply():
        import asyncpg
        conn = await asyncpg.connect(os.environ["TEST_DATABASE_URL"])
        shown = await note_tool.waiting(conn)
        result = await note_tool.answer(conn, first, " Now a tempo "), await note_tool.answer(conn, 999, "x")
        await conn.close()
        return shown, result
    shown, result = asyncio.run(reply())
    assert len(shown) == 2 and f"#{first} wall-sit (draft" in shown[0] and result == (True, False)
    assert notes()[0]["answer"] == "Now a tempo" and waiting() == {"wall-sit": 1}
    admin(client, "POST", f"drafts/sumo-squat/notes/{second}/remove")
    assert len(notes()) == 2, "only from the exercise it's on"
    admin(client, "POST", "drafts/wall-sit/approve")
    assert "tempo" not in client.get("/api/exercises/wall-sit?v=1").text.lower()
    with TestClient(app_with(os.environ["TEST_DATABASE_URL"])) as again:
        assert len(admin(again, "GET", "drafts/wall-sit").json()["notes"]) == 2
    assert [n["id"] for n in admin(client, "POST", f"drafts/wall-sit/notes/{second}/remove").json()["notes"]] == [first]


def test_taking_one_back_and_approving_it_again(client):
    for version in (1, 2):
        assert admin(client, "POST", "drafts/wall-sit/approve").json() == {"version": version} and listed(client)["wall-sit"]["version"] == version
        assert admin(client, "POST", "drafts/wall-sit/reopen").status_code == 200 and "wall-sit" not in listed(client)
    assert admin(client, "POST", "drafts/wall-sit/reject", json={"note": " Too long "}).status_code == 200
    draft = admin(client, "GET", "drafts/wall-sit").json()
    assert (draft["status"], draft["note"], draft["offered_version"]) == ("rejected", "Too long", None)
    assert admin(client, "POST", "drafts/sumo-squat/reject", json={"note": 5}).status_code == 422


def test_a_draft_dropped_from_the_files_goes_unless_the_coach_used_it(client):
    async def add():
        import asyncpg
        conn = await asyncpg.connect(os.environ["TEST_DATABASE_URL"])
        for name, status, edited in (("old-a", "draft", False), ("old-b", "draft", True), ("old-c", "rejected", False), ("old-d", "draft", False)):
            await conn.execute("INSERT INTO exercise_drafts (id, position, status, edited, content) SELECT $1, 1, $2, $3, content FROM exercise_drafts WHERE id = 'wall-sit'", name, status, edited)
        await conn.close()
    assert len(admin(client, "GET", "drafts").json()["drafts"]) == len(WRITTEN)
    asyncio.run(add())
    admin(client, "POST", "drafts/old-d/notes", json={"body": "Keep"})
    with TestClient(app_with(os.environ["TEST_DATABASE_URL"])) as again:
        ids = {d["id"] for d in admin(again, "GET", "drafts").json()["drafts"]}
        assert {i for i in ids if i.startswith("old-")} == {"old-b", "old-c", "old-d"} and len(ids) == len(WRITTEN) + 3


def test_an_approved_exercise_can_have_a_baseline(client):
    row = {**recording(), "exercise": "box-squat"}
    assert client.post("/api/admin/baselines", json={**row, "exercise": "no-such"}, headers=AUTH).status_code == 422
    assert client.post("/api/admin/baselines", json=row, headers=AUTH).json() == {"version": 1}, "it can be recorded while it's a draft"
    assert admin(client, "POST", "baselines/box-squat/1/publish").status_code == 409, "but only published once approved"
    assert client.get("/api/baselines").json()["baselines"] == []
    admin(client, "POST", "drafts/box-squat/approve")
    assert admin(client, "POST", "baselines/box-squat/1/publish").status_code == 200
    assert {d["id"] for d in admin(client, "GET", "drafts").json()["drafts"] if d["recorded"]} == {"box-squat"}


def test_a_draft_and_its_technique_are_approved_together(client):
    row = {**recording(), "exercise": "box-squat", "demo": demo(), "extra": {"view": "anterior", "replay": recording()["views"]["lateral"]["replay"]}}
    admin(client, "POST", "baselines", json=row)
    assert admin(client, "GET", "drafts/box-squat").json()["technique"] == 1
    for wrong, code in ((9, 404), ("1", 422), (True, 422)):
        assert admin(client, "POST", "drafts/box-squat/approve", json={"technique": wrong}).status_code == code
        assert "box-squat" not in listed(client), "neither happens without the other"
    assert admin(client, "POST", "drafts/box-squat/approve", json={"technique": 1}).status_code == 200 and "box-squat" in listed(client)
    shared = client.get("/api/baselines").json()["baselines"][0]["record"]
    assert shared["demo"] == demo() and "extra" not in shared


def test_edits_and_decisions_survive_a_restart(client):
    changed = written("wall-sit")
    changed["name"] = "Wall chair"
    assert admin(client, "PUT", "drafts/wall-sit", json=changed).json()["exercise"] == changed
    assert admin(client, "PUT", "drafts/sumo-squat", json=written("sumo-squat")).status_code == 200
    assert admin(client, "PUT", "drafts/sumo-squat", json={}).status_code == 422
    admin(client, "POST", "drafts/step-up/approve")
    admin(client, "POST", "drafts/pull-up/reject", json={"note": ""})

    async def older(exercise):
        import asyncpg
        conn = await asyncpg.connect(os.environ["TEST_DATABASE_URL"])
        await conn.execute("UPDATE exercise_drafts SET content = jsonb_set(content, '{summary}', '\"Old words\"') WHERE id = ANY($1::text[])", exercise)
        await conn.close()
    asyncio.run(older(["sumo-squat", "wall-sit", "pull-up"]))
    with TestClient(app_with(os.environ["TEST_DATABASE_URL"])) as again:
        now = {d["id"]: d for d in admin(again, "GET", "drafts").json()["drafts"]}
        assert (now["wall-sit"]["name"], now["wall-sit"]["edited"], now["wall-sit"]["summary"]) == ("Wall chair", True, "Old words")
        assert now["sumo-squat"]["summary"] == written("sumo-squat")["summary"] and not now["sumo-squat"]["edited"], "untouched ones follow the file"
        assert (now["step-up"]["status"], now["pull-up"]["status"], now["pull-up"]["summary"]) == ("approved", "rejected", "Old words")
        assert "step-up" in listed(again) and len(listed(again)) == 39
        assert again.get("/api/exercises").json()["exercises"][:38] == json.loads((LIBRARY / "index.json").read_text(encoding="utf-8"))["exercises"]
