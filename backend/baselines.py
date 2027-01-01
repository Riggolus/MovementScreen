"""Checks a coach's recording before it is stored. Mirrors readReference() in static/reference/reference.js."""
from __future__ import annotations

import math
import re
from datetime import datetime

VERSION = 1
MIN_REPS = 3
MAX_REPS, MAX_LEVELS, MAX_TEXT = 40, 40, 600_000
STEP = {"knee_bend": 8, "hip_drop": 0.04, "arm_pull": 0.1, "trunk_lean": 5, "hip_lift": 2, "elbow_up": 0.1,
        "hands_up": 0.08, "elbow_bend": 8, "arm_lower": 10, "hand_up": 0.08, "hips_low": 0.04, "stand_up": 8,
        "hip_open": 8, "hip_close": 5, "hips_rise": 0.08, "arms_out": 8, "hands_apart": 0.2, "hands_out": 0.2,
        "knees_over": 0.05, "tilt": 2, "legs_apart": 4, "knees_apart": 0.05, "reach": 0.06}
FAMILIES = ("trunk_lean", "heel_rise", "knee_cave", "knee_outside", "hip_shift", "side_lean", "knee_inside", "knee_bend",
            "hip_line", "hip_bend", "hands_uneven", "press_height", "trunk_rise", "pull_height")
MEASURES = {"hands_uneven", "heel_rise", "hip_bend", "hip_sag", "hip_sag_knees", "hip_shift", "knee_bend",
            "knee_cave_both", "knee_cave_left", "knee_cave_right", "knee_inside_both", "knee_inside_left",
            "knee_inside_right", "knee_outside_both", "knee_outside_left", "knee_outside_right", "plank_sag", "side_lean",
            "trunk_lean", "trunk_rise"}
_ID = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
_BASE64 = re.compile(r"[A-Za-z0-9+/]+={0,2}")


class BadRecording(ValueError):
    pass


def _need(ok: bool, what: str) -> None:
    if not ok:
        raise BadRecording(what)


def _dict(v, what: str) -> dict:
    _need(isinstance(v, dict), f"{what} is missing")
    return v


def _number(v, what: str, low: float = -1e6, high: float = 1e9):
    _need(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and low <= v <= high, f"{what} is not a sensible number")
    return v


def _id(v, what: str) -> str:
    _need(isinstance(v, str) and len(v) <= 80 and _ID.fullmatch(v) is not None, f"{what} is not valid")
    return v


def _along(v, what: str) -> dict:
    for measure, values in _dict(v, what).items():
        _need(measure in MEASURES and isinstance(values, list) and len(values) <= MAX_LEVELS, f"{what} is damaged")
        for x in values:
            if x is not None:
                _number(x, what)
    return v


def _rep(r) -> dict:
    r = _dict(r, "a rep")
    _need(isinstance(r.get("use"), bool) and isinstance(r.get("faults"), list) and len(r["faults"]) <= 50, "a rep is damaged")
    return {
        "depth": _number(r.get("depth"), "depth", 0), "seconds": _number(r.get("seconds"), "seconds", 0),
        **{k: _number(r[k], k, 0) for k in ("start", "bottom", "end") if k in r},
        "use": r["use"], "faults": [_id(f, "a fault") for f in r["faults"]],
        "down": _along(r.get("down"), "the way down"), "up": _along(r.get("up"), "the way up"),
    }


def _replay(r) -> dict:
    r = _dict(r, "the replay")
    out = {"aspect": _number(r.get("aspect"), "the picture shape", 0.1, 10), "mirrored": bool(r.get("mirrored"))}
    for k in ("t", "xy", "vis"):
        _need(isinstance(r.get(k), str) and len(r[k]) <= MAX_TEXT and _BASE64.fullmatch(r[k]) is not None, "the replay is damaged")
        out[k] = r[k]
    return out


def _view(v) -> dict:
    v = _dict(v, "a view")
    _need(isinstance(v.get("measure"), str) and v["measure"] in STEP and v.get("step") == STEP[v["measure"]], "a view uses an unknown measure")
    _need(isinstance(v.get("reps"), list) and 0 < len(v["reps"]) <= MAX_REPS, "a view has no reps")
    _need(v.get("side") in (None, "left", "right"), "the side is not valid")
    return {"measure": v["measure"], "from": _number(v.get("from"), "the first level", 0), "step": v["step"],
            "reps": [_rep(r) for r in v["reps"]], "side": v.get("side"), **({"replay": _replay(v["replay"])} if v.get("replay") else {})}


def read_recording(raw) -> dict:
    """The parts of a recording that are understood, or BadRecording. Anything else in it is dropped."""
    raw = _dict(raw, "the recording")
    _need(raw.get("version") == VERSION, "this server does not know this kind of recording")
    try:
        datetime.fromisoformat(str(raw.get("recorded_at")).replace("Z", "+00:00"))
    except ValueError:
        raise BadRecording("the date is not valid") from None
    margins, views = _dict(raw.get("margins"), "the allowed difference"), _dict(raw.get("views"), "the views")
    _need(any(k in margins for k in FAMILIES), "the allowed difference is missing")
    _need(0 < len(views) <= 2 and set(views) <= {"anterior", "lateral"}, "the views are not valid")
    return {
        "version": VERSION, "exercise": _id(raw.get("exercise"), "the exercise"), "recorded_at": raw["recorded_at"],
        "lean_allowance": _number(raw.get("lean_allowance"), "the lean allowance", 0, 45),
        "margins": {k: _number(margins[k], f"the allowed {k}", 0, 1000) for k in FAMILIES if k in margins},
        "views": {k: _view(v) for k, v in views.items()},
    }


def is_usable(record: dict) -> bool:
    """Enough good reps, from at least one view."""
    return any(sum(r["use"] for r in v["reps"]) >= MIN_REPS for v in record["views"].values())


def for_everyone(record: dict) -> dict:
    """What users download: the numbers, without the coach's replay."""
    return {**record, "active": True, "views": {k: {x: y for x, y in v.items() if x != "replay"} for k, v in record["views"].items()}}
