"""Changing a draft exercise. The app checks the whole format; this only lets the coach's own parts through."""
from __future__ import annotations

import copy
import math

PAIN_AREAS = ("Foot or ankle", "Knee", "Hip", "Lower back", "Upper back or neck", "Shoulder", "Other")


class BadDraft(ValueError):
    pass


def _text(value, what: str, limit: int = 600) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise BadDraft(f"{what} needs 1 to {limit} characters")
    return value.strip()


def _number(value, what: str, low: float, high: float, whole: bool = True):
    if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise BadDraft(f"{what} must be {low} to {high}")
    return value


def _list(value, what: str, low: int, high: int) -> list:
    if not isinstance(value, list) or not low <= len(value) <= high:
        raise BadDraft(f"{what} needs {low} to {high} lines")
    return value


def _same(value, stored: list, what: str) -> list:
    if not isinstance(value, list) or len(value) != len(stored) or not all(isinstance(v, dict) for v in value):
        raise BadDraft(f"{what} can't be added or removed")
    return list(zip(stored, value))


def _part(sent: dict, name: str) -> dict:
    if not isinstance(sent.get(name), dict):
        raise BadDraft(f"{name} is missing")
    return sent[name]


def with_changes(stored: dict, sent) -> dict:
    """The stored exercise with what the coach may change taken from the one sent. Everything else is ignored."""
    if not isinstance(sent, dict):
        raise BadDraft("that isn't an exercise")
    new = copy.deepcopy(stored)
    planning, guide, dose = (_part(sent, k) for k in ("planning", "guide", "dose"))
    new["name"] = _text(sent.get("name"), "the name", 60)
    new["summary"] = _text(sent.get("summary"), "the summary", 200)
    new["planning"]["level"] = _number(planning.get("level"), "the level", 1, 3)
    areas = _list(planning.get("avoid_with_pain"), "pain areas", 0, len(PAIN_AREAS))
    if any(a not in PAIN_AREAS for a in areas):
        raise BadDraft("a pain area isn't known")
    new["planning"]["avoid_with_pain"] = [a for a in PAIN_AREAS if a in areas]
    new["guide"]["steps"] = [_text(s, "each step") for s in _list(guide.get("steps"), "the steps", 1, 8)]
    new["guide"]["safety"] = _text(guide.get("safety"), "the safety note")
    if "camera" in new["guide"]:
        new["guide"]["camera"] = _text(guide.get("camera"), "the camera line")
    for key, high in (("sets", 10), ("reps", 100), ("seconds", 600)):
        if key in new["dose"]:
            new["dose"][key] = _number(dose.get(key), key, 1, high)
    new["dose"]["rest_s"] = _number(dose.get("rest_s"), "the rest", 0, 600)
    for prompt, given in _same(sent.get("prompts", []), new.get("prompts", []), "voice lines"):
        prompt["say"] = _text(given.get("say"), "each voice line")
        prompt["at_s"] = _number(given.get("at_s"), "the time of a voice line", 0, new["dose"]["seconds"] - 1)
    if "tracking" in new:
        tracking = _part(sent, "tracking")
        new["tracking"]["start_say"] = _text(tracking.get("start_say"), "the first voice line")
        for fault, given in _same(tracking.get("faults"), new["tracking"]["faults"], "form checks"):
            fault["name"] = _text(given.get("name"), "the name of a form check", 60)
            fault["cue"] = _text(given.get("cue"), "each cue")
            for side in ("over", "under"):
                # A named limit is shared with the screening, so it isn't changed here
                if isinstance(fault.get(side), (int, float)):
                    fault[side] = _number(given.get(side), "a limit", -360, 360, whole=False)
    return new
