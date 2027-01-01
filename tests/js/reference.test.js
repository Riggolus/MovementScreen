import { follow } from '../helpers/demo_people.js';
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createCoach, forSide } from '../../static/exercises/coach.js';
import { createWorkout } from '../../static/exercises/workout.js';
import { problemsIn } from '../../static/exercises/schema.js';
import { DEFAULT_THRESHOLDS as limits } from '../../static/analysis/thresholds.js';
import { STEP, canRecord, depthMeasure, draftFrom, getReference, isReady, openReplay, outlineOf, readReference, isCompared, recordingOf, referenceFor, techniqueOf, saveReference, deleteReference } from '../../static/reference/reference.js';
import { measureSegment, outsideAt, rangeOverlay } from '../../static/reference/range_overlay.js';
import { createReplayRecorder } from '../../static/replay/replay_data.js';
import { comparisonHtml } from '../../static/reference/reference_view.js';
import { bridgePose, kneePushUpPose, pressPose, pushUpPose, rowPose, splitFront, splitSide, squatFront, squatSide } from '../helpers/people.js';

const squat = JSON.parse(fs.readFileSync(new URL('../../static/exercises/library/squat.json', import.meta.url), 'utf8'));
const POSE = { anterior: squatFront, lateral: squatSide };

/** Stand for 1.5 s, then one entry of reps after another. An entry may be a function of how far through the rep it is. */
function doReps(view, reps, { ms = 2600, fps = 30, ...how } = {}) {
  const coach = createCoach(how.exercise ?? squat, { view, limits, ...how }), said = [];
  const total = reps.length * ms;
  for (let t = 0; t < 1500 + total + 600; t += 1000 / fps) {
    const at = t - 1500, moving = at >= 0 && at < total, through = moving ? (at % ms) / ms : 0;
    const rep = reps[moving ? Math.floor(at / ms) : 0], change = typeof rep === 'function' ? rep(through) : rep;
    const s = coach.update(POSE[view]((1 - Math.cos(through * 2 * Math.PI)) / 2, change), t);
    if (s.say) said.push(s.say);
    if (s.phase === 'done') break;
  }
  return { ...coach.finish(), said };
}
function recordAll({ front = Array(5).fill({}), side = Array(5).fill({}) } = {}) {
  const exercise = recordingOf(squat);
  return draftFrom(squat, [['anterior', front], ['lateral', side]].map(([view, reps]) => ({ step: { view }, result: doReps(view, reps, { exercise, record: true }) })), { now: new Date('2026-12-29') });
}
const coachReps = recordAll();
const side = referenceFor(coachReps, 'lateral'), front = referenceFor(coachReps, 'anterior');

test('recording keeps the path of each rep and never corrects the coach', () => {
  assert.deepEqual(problemsIn(recordingOf(squat)), []);
  const r = doReps('lateral', Array(5).fill({ lean: 70 }), { exercise: recordingOf(squat), record: true });
  assert.deepEqual(r.said, ['Recording. Use your best technique, at a steady pace.', 'one', 'two', 'three', 'four. One more.', 'five']);
  assert.ok(r.reps.every(x => x.path.faults.includes('chest-down')), 'but they can see what the app would have said');
  assert.ok(isReady(coachReps, 'anterior') && isReady(coachReps, 'lateral'));
  const [half, bottom, up] = outlineOf(coachReps, 'lateral', 'trunk_lean');
  assert.ok(Math.abs(bottom - 40) < 3 && half > 15 && half < 32 && Math.abs(half - up) < 2, `${half} ${bottom} ${up}`);
  assert.deepEqual(readReference(JSON.parse(JSON.stringify(coachReps))), coachReps);
});

test('the same technique passes at another speed, depth, frame rate or from either view', () => {
  for (const [name, reps, how] of [['same', {}, {}], ['slow', {}, { ms: 5000 }], ['quick', {}, { ms: 1700 }], ['slow phone', {}, { fps: 12 }], ['shallower', { knee: 98, lean: 34 }, {}], ['a bit deeper', { knee: 78, lean: 43 }, {}]]) {
    const r = doReps('lateral', Array(4).fill(reps), { ...how, reference: side });
    assert.equal(r.reps.length, 4, name);
    assert.ok(r.reps.every(x => x.past.length === 0), `${name}: ${JSON.stringify(r.reps.map(x => x.past))}`);
  }
  const r = doReps('anterior', Array(4).fill({}), { reference: front });
  assert.deepEqual([r.faults, r.compared], [{}, true]);
});

test('leaning further than the coach is caught before the fixed limit', () => {
  const lean = [{}, { lean: 54 }, {}];
  assert.deepEqual(doReps('lateral', lean).faults, {});
  const r = doReps('lateral', lean, { reference: side });
  assert.deepEqual(r.reps.map(x => x.faults), [[], ['chest-down'], []]);
  assert.deepEqual(r.reps[1].limits, []);
  assert.ok(r.said.includes('Chest up'), r.said.join());
  assert.equal(r.said.at(-1), 'three. Better.');
  // Standing up straighter than the coach isn't a fault
  assert.deepEqual(doReps('lateral', [{ lean: 22 }, { lean: 22 }], { reference: side }).faults, {});
});

test('a chest that drops only on the way up is caught, and says where', () => {
  // Same bottom position, but the hips rise first
  const rises = through => (through > 0.55 && through < 0.97 ? { lean: 40 + 45 * Math.min(1, (through - 0.55) / 0.1) } : {});
  const r = doReps('lateral', [{}, rises, {}], { reference: side });
  assert.deepEqual(r.reps.map(x => x.faults), [[], ['chest-down'], []]);
  assert.equal(r.reps[1].past[0].part, 'up');
  const html = comparisonHtml([{ step: { exercise: squat, view: 'lateral' }, result: r, report: { worked: true, set: 'Set 1 of 2' } }]);
  assert.match(html, /Set 1 of 2, rep 2: chest dropped forward coming up, \d+° past what you allow/);
});

test('one knee is caught from the front, and named once', () => {
  const r = doReps('anterior', [{}, { cave: 8, only: 'left' }, { cave: 8 }], { reference: front });
  assert.deepEqual(r.reps.map(x => x.faults), [[], ['left-knee-in'], ['knees-in']]);
});

test("a coach's own shift or bow isn't taught to anyone", () => {
  const crooked = referenceFor(recordAll({ front: Array(5).fill({ shift: 4, lean: 5 }) }), 'anterior');
  const r = doReps('anterior', [{}, { shift: -4, lean: -5 }, { shift: 4, lean: 5 }], { reference: crooked });
  assert.deepEqual(r.faults, {});
  // Knees that travel outward are fine for the coach, but straight knees are still fine too
  const wide = referenceFor(recordAll({ front: Array(5).fill({ cave: -3 }) }), 'anterior');
  assert.deepEqual(doReps('anterior', [{}, {}], { reference: wide }).faults, {});
});

test('bad reps can be left out, and too few means no comparison', () => {
  const draft = recordAll({ side: [{}, { lean: 65 }, {}, {}, {}] }), reps = draft.views.lateral.reps;
  reps[1].use = false;
  assert.ok(Math.abs(outlineOf(draft, 'lateral', 'trunk_lean')[1] - 40) < 3);
  reps[0].use = reps[2].use = false;
  assert.equal(referenceFor(draft, 'lateral'), null);
  assert.equal(draftFrom(squat, [{ step: { view: 'lateral' }, result: { reps: [] } }]), null);
});

test('longer thighs allow more lean', () => {
  const r = doReps('lateral', [{ lean: 54 }], { reference: referenceFor(coachReps, 'lateral', 8) });
  assert.deepEqual(r.faults, {});
});

test('a workout uses the recording for its view, and not while recording', () => {
  const asked = [], find = ({ id }, view) => { asked.push(`${id} ${view}`); return null; };
  createWorkout([{ exercise: squat, views: ['lateral'] }], limits, null, find).tick(null, 0);
  createWorkout([{ exercise: squat, views: ['lateral'], record: true }], limits, null, find).tick(null, 0);
  assert.deepEqual(asked, ['squat lateral']);
});

test('saved recordings are kept apart, and damaged ones are ignored', () => {
  const kept = {};
  globalThis.localStorage = { getItem: k => kept[k] ?? null, setItem: (k, v) => { kept[k] = v; } };
  assert.equal(getReference('squat'), null);
  saveReference({ ...coachReps, active: true });
  assert.equal(getReference('squat').active, true);
  assert.equal(getReference('constructor'), null);
  for (const change of [r => { r.version = 2; }, r => { r.margins.trunk_lean = 'x'; }, r => { r.views.lateral.step = 0; }, r => { r.views.lateral.reps[0].down.trunk_lean = ['<b>']; }, r => { r.views.lateral.reps[0].up.toString = [1]; }, r => { r.views.back = {}; }]) {
    const bad = structuredClone(coachReps); change(bad);
    assert.equal(readReference(bad), null, change.toString());
  }
  for (const junk of [null, 1, [], {}]) assert.equal(readReference(junk), null);
  kept.ms_references = '{broken';
  assert.equal(getReference('squat'), null);
  saveReference(coachReps); deleteReference('squat');
  assert.equal(getReference('squat'), null);
  delete globalThis.localStorage;
});

test('reps can be watched back, and the range drawn agrees with how reps are judged', () => {
  const recorder = createReplayRecorder(), exercise = recordingOf(squat), coach = createCoach(exercise, { view: 'lateral', limits, record: true }), aspect = 0.75;
  recorder.startSegment({ aspect, mirrored: true, set: 0 });
  // A long wait first, then five reps, the last leaning too far
  for (let t = 5000; t < 40000; t += 33) {
    const at = t - 20000, moving = at >= 0 && at < 13000, pose = squatSide(moving ? (1 - Math.cos(at / 2600 * 2 * Math.PI)) / 2 : 0, at > 10400 ? { lean: 62 } : {});
    recorder.add(t, pose.map(l => ({ ...l, x: l.x / aspect })));
    if (coach.update(pose, t).phase === 'done') break;
  }
  const draft = draftFrom(squat, [{ step: { view: 'lateral' }, result: coach.finish() }], { segments: recorder.finish().segments }), view = draft.views.lateral;
  assert.deepEqual(readReference(JSON.parse(JSON.stringify(draft))), draft);
  const segment = openReplay(view), faults = squat.tracking.faults.filter(f => f.during === 'bottom');
  assert.ok(segment.t[0] > 19000 && segment.mirrored && JSON.stringify(view.replay).length < 60000, 'the wait is left out');
  const frames = measureSegment(segment, 'lateral', view, faults), range = referenceFor(draft, 'lateral');
  const out = view.reps.map(r => frames.filter(f => f.t >= r.start && f.t <= r.end && outsideAt(range, f, faults).length).length);
  assert.deepEqual(out.slice(0, 4), [0, 0, 0, 0]);
  assert.ok(out[4] > 5, out.join());
  const low = frames.reduce((a, b) => (Math.abs(b.t - view.reps[0].bottom) < Math.abs(a.t - view.reps[0].bottom) ? b : a));
  assert.ok(Math.abs(low.depth - view.reps[0].depth) < 2 && Math.abs(range.limit('trunk_lean', low.depth, low.way) - 52) < 3);
  assert.equal(openReplay({ ...view, replay: { ...view.replay, vis: '' } }), null);
  assert.equal(openReplay({ ...view, replay: undefined }), null, 'recordings from before replays');
});

// ── Single-arm row ────────────────────────────────────────
const row = JSON.parse(fs.readFileSync(new URL('../../static/exercises/library/single-arm-row.json', import.meta.url), 'utf8'));
/** One set of the row, through the workout, as the app does it. */
function doRow(side, reps, { record = false, reference = null, segments = null } = {}) {
  const item = record ? { exercise: recordingOf(row), views: ['lateral'], record: true, side } : { exercise: { ...row, dose: { ...row.dose, sets: 1, reps: reps.length } }, first_side: side };
  const workout = createWorkout([item], limits, null, () => reference), pose = rowPose(side), said = [];
  for (let t = 0; t < 2500 + reps.length * 2600 + 600 && !workout.done.length; t += 33) {
    const at = t - 2000, i = Math.floor(at / 2600), through = at >= 0 && i < reps.length ? (at % 2600) / 2600 : 0, change = reps[Math.min(reps.length - 1, Math.max(0, i))];
    const l = pose((1 - Math.cos(through * 2 * Math.PI)) / 2, typeof change === 'function' ? change(through) : change);
    segments?.add(t, l);
    const s = workout.tick(l, t, 1);
    if (s.say) said.push(s.say);
  }
  workout.end();
  return { done: workout.done, said, ...workout.done[0].result };
}
const rowRecord = (side = 'left', reps = Array(5).fill({})) => {
  const segments = createReplayRecorder();
  segments.startSegment({ aspect: 1, mirrored: false, set: 0 });
  return draftFrom(row, doRow(side, reps, { record: true, segments }).done, { segments: segments.finish().segments });
};
const coachRow = rowRecord(), rowRange = referenceFor(coachRow, 'lateral');

test('one side of a row is recorded, and used for both', () => {
  const { views: { lateral }, margins } = coachRow;
  assert.equal(lateral.reps.length, 5);
  assert.deepEqual([lateral.measure, lateral.side, margins.trunk_lean], ['arm_pull', 'left', 15]);
  assert.ok(lateral.reps.every(r => !('arm_pull' in r.down) && r.down.trunk_lean.some(v => v !== null) && r.down.trunk_rise.some(v => v !== null)));
  assert.deepEqual(readReference(JSON.parse(JSON.stringify(coachRow))), coachRow);
  assert.ok(openReplay(lateral));
  for (const side of ['left', 'right']) {
    const r = doRow(side, Array(3).fill({}), { reference: rowRange });
    assert.equal(r.reps.length, 3, side);
    assert.deepEqual([r.faults, r.compared], [{}, true], side);
  }
  assert.match(doRow('right', [{}], { record: true }).done[0].step.exercise.guide.steps[0], /right hand/);
});

test('a row that lifts the body or stops short of the coach is caught before the fixed limits', () => {
  const change = [{}, { rise: 16 }, { pull: 0.66 }];
  assert.deepEqual(doRow('left', change).faults, {}, 'inside the fixed limits');
  const r = doRow('left', change, { reference: rowRange });
  assert.deepEqual(r.reps.map(x => x.faults), [[], ['swinging'], ['short-pull']]);
  assert.ok(r.said.includes('Body still'), r.said.join());
  const html = comparisonHtml([{ step: { exercise: row, view: 'lateral' }, result: r, report: { worked: true, set: 'Set 1' } }]);
  assert.match(html, /rep 2: body lifted with the weight (while pulling|at the top|while lowering), \d+° past/);
  assert.match(html, /rep 3: short pull, \d+% past what you allow/);
});

test('jerking to start the pull is caught, even when the top looks right', () => {
  const jerk = through => (through > 0.12 && through < 0.3 ? { rise: 40 } : {});
  const r = doRow('left', [{}, jerk, {}], { reference: rowRange });
  assert.deepEqual(r.reps[0].faults, []);
  assert.deepEqual([r.reps[1].limits, r.reps[1].past.map(p => [p.id, p.part])], [[], [['swinging', 'down']]], JSON.stringify(r.reps[1]));
});

test('the range drawn over a row matches how it is judged', () => {
  const faults = row.tracking.faults, v = coachRow.views.lateral, frames = measureSegment(openReplay(v), 'lateral', v, faults);
  assert.equal(frames.filter(f => outsideAt(rowRange, f, faults).length).length, 0);
  assert.ok(Math.abs(rowRange.limit('trunk_lean', 0.9, 'down', 'under') - 50) < 3);
  assert.ok(Math.abs(rowRange.reach - (v.reps[0].depth - 0.15)) < 0.05);
  assert.equal(side.reach, null, 'a squat is never told to go as low as the coach');
});

test('recordings from before the row still open', () => {
  const old = structuredClone(coachReps);
  delete old.margins.trunk_rise; delete old.margins.pull_height;
  assert.deepEqual(readReference(old), coachReps);
});

test("a variation uses its parent's technique until it has its own", () => {
  const has = (...ids) => id => (ids.includes(id) ? id : null), goblet = { id: 'goblet-squat', parent: 'squat' };
  assert.deepEqual([has('squat'), has('squat', 'goblet-squat'), has('push-up')].map(find => techniqueOf(goblet, find)), ['squat', 'goblet-squat', null]);
  assert.equal(techniqueOf({ id: 'squat' }, has('goblet-squat')), null, 'never the other way round');
});

// ── Every other exercise that counts reps ─────────────────
const LIBRARY = new URL('../../static/exercises/library/', import.meta.url);
const everyExercise = JSON.parse(fs.readFileSync(new URL('index.json', LIBRARY), 'utf8')).exercises.map(e => JSON.parse(fs.readFileSync(new URL(`${e.id}.json`, LIBRARY), 'utf8')));
const file = id => everyExercise.find(e => e.id === id);
const mirrored = l => l.map((_, i) => { const from = l[i < 11 ? i : i % 2 ? i + 1 : i - 1]; return { ...from, x: 1 - from.x }; });
const hingeAt = (k, o) => squatSide(k, { knee: 160, lean: 65, ...o }), eitherLeg = (k, o, s) => (s === 'right' ? mirrored(hingeAt(k, o)) : hingeAt(k, o));
/** Poses for each view, and a small change for each that only the recording should catch. */
const CASES = {
  'goblet-squat': [{ anterior: squatFront, lateral: squatSide }, [['lateral', { lean: 54 }, 'chest-down']]],
  'split-squat': [{ anterior: (k, o, s) => splitFront(s, k, o), lateral: (k, o, s) => splitSide(s, k) }, [['anterior', { cave: 6.5 }, 'knee-in']]],
  'hip-hinge': [{ lateral: hingeAt }, [['lateral', { knee: 138 }, 'squatting']]],
  'romanian-deadlift': [{ lateral: hingeAt }, [['lateral', { knee: 138 }, 'squatting']]],
  'single-leg-deadlift': [{ lateral: eitherLeg }, [['lateral', { knee: 138 }, 'squatting']]],
  'glute-bridge': [{ lateral: bridgePose }, [['lateral', { top: 0.77 }, 'hips-short'], ['lateral', { far: 12 }, 'feet-far']]],
  'push-up': [{ lateral: pushUpPose }, [['lateral', { sag: 8 }, 'hips-low'], ['lateral', { sag: -12 }, 'hips-high']]],
  'knee-push-up': [{ lateral: kneePushUpPose }, [['lateral', { sag: 5.5 }, 'hips-low'], ['lateral', { sag: -10 }, 'hips-high']]],
  'overhead-press': [{ anterior: (k, o) => pressPose(k, { top: 1.2, ...o }) }, [['anterior', { left: 0.83 }, 'left-behind'], ['anterior', { top: 0.9 }, 'short-press']]],
};
/** Each view is a set, as in the app. change: { view: [a change for each rep] } */
function doWorkout(exercise, poses, s, change = {}, { record = false, reference = null, segments = null } = {}) {
  const views = exercise.guide.views, each = exercise.dose.each_side;
  const item = record ? { exercise: recordingOf(exercise), views, record: true, side: each ? s : null } : { exercise: { ...exercise, dose: { ...exercise.dose, each_side: false, reps: 3 } }, views, side: each ? s : null };
  const workout = createWorkout([item], limits, null, (_, view) => reference && referenceFor(reference, view));
  let from = null, i = -1;
  for (let t = 0; t < 120000 && workout.done.length < views.length; t += 33) {
    const { view } = workout.step, set = workout.done.length;
    if (set !== i) { i = set; from = null; segments?.startSegment({ aspect: 1, mirrored: false, set }); }
    const through = from === null ? 0 : ((t - from) % 2600) / 2600, rep = from === null ? 0 : Math.floor((t - from) / 2600), list = change[view] ?? [];
    const l = poses[view]((1 - Math.cos(through * 2 * Math.PI)) / 2, list[rep] ?? {}, s);
    segments?.add(t, l);
    const state = workout.tick(l, t, 1);
    if (from === null && state.mode === 'work' && /^0 of/.test(state.message ?? '')) from = t + 100;
  }
  return workout.done;
}
test("a goblet squat is compared with a recorded bodyweight squat", () => {
  const [poses] = CASES['goblet-squat'], goblet = file('goblet-squat'), views = goblet.guide.views;
  const recorded = draftFrom(squat, doWorkout(squat, poses, null, {}, { record: true })), reference = techniqueOf(goblet, id => (id === 'squat' ? recorded : null));
  const found = (change, ref) => doWorkout(goblet, poses, null, { lateral: [change, change, change] }, { reference: ref })[views.indexOf('lateral')].result.reps.flatMap(r => r.faults.map(f => f.id ?? f));
  assert.equal(reference, recorded);
  assert.deepEqual(found({}, reference), []);
  assert.ok(found({ lean: 54 }, reference).includes('chest-down'), 'further forward than the coach');
  assert.ok(!found({ lean: 54 }, null).includes('chest-down'), 'the usual limit alone allows it');
});
const quietCtx = () => { const words = []; return { words, ctx: new Proxy({ measureText: t => ({ width: t.length * 6 }), fillText: t => words.push(t) }, { get: (o, k) => o[k] ?? (() => {}), set: () => true }) }; };

test('everything that counts reps can be recorded, and holds cannot yet', () => {
  const can = everyExercise.filter(canRecord);
  assert.deepEqual(can.map(e => e.id).sort(), [...Object.keys(CASES), 'single-arm-row', 'squat'].sort());
  for (const e of can) for (const [view, rule] of Object.entries(e.tracking.reps)) {
    assert.ok(STEP[depthMeasure(rule.measure)] > 0, `${e.id} ${view}`);
    assert.ok(e.tracking.faults.some(isCompared), e.id);
    assert.deepEqual(problemsIn(forSide(recordingOf(e), e.dose.each_side ? 'left' : null)), []);
  }
});

for (const [id, [poses, small]] of Object.entries(CASES)) test(`${id}: recorded once, and compared on every side`, () => {
  const exercise = file(id), views = exercise.guide.views, segments = createReplayRecorder();
  const record = draftFrom(exercise, doWorkout(exercise, poses, 'left', {}, { record: true, segments }), { segments: segments.finish().segments });
  assert.deepEqual(Object.values(record.views).map(v => v.reps.length), views.map(() => 5));
  assert.deepEqual(readReference(JSON.parse(JSON.stringify(record))), record);
  for (const s of exercise.dose.each_side ? ['left', 'right'] : ['left']) {
    const same = doWorkout(exercise, poses, s, {}, { reference: record });
    assert.deepEqual(same.map(d => [d.result.reps.length, d.result.faults, d.result.compared]), views.map(() => [3, {}, true]), `${s} ${JSON.stringify(same.map(d => [d.result.reps, d.result.compared]))}`);
    for (const [view, change, fault] of small) {
      const how = { [view]: [{}, change, {}] }, set = done => done[views.indexOf(view)].result;
      assert.deepEqual(set(doWorkout(exercise, poses, s, how)).faults, {}, `${fault} is inside the fixed limits`);
      const r = set(doWorkout(exercise, poses, s, how, { reference: record }));
      assert.deepEqual(r.reps.map(x => x.faults), [[], [fault], []], `${s} ${fault}`);
      assert.match(comparisonHtml([{ step: { exercise: forSide(exercise, exercise.dose.each_side ? s : null), view }, result: r, report: { worked: true, set: 'Set 1' } }]), /rep 2: .* past what you allow \(only your recording/);
    }
  }
  // Watching it back: never outside its own range, and something is drawn
  for (const view of views) {
    const named = forSide(exercise, exercise.dose.each_side ? 'left' : null), v = record.views[view], segment = openReplay(v), { faults, reps } = named.tracking;
    const frames = measureSegment(segment, view, { ...v, measure: reps[view].measure }, faults), range = referenceFor(record, view);
    assert.equal(frames.filter(f => f.depth !== null && outsideAt(range, f, faults).length).length, 0, view);
    const draw = rangeOverlay({ frames, view, side: v.side, aspect: 1, faults, reference: () => range }), { ctx, words } = quietCtx();
    const at = [...segment.t].findIndex(t => t >= v.reps[2].bottom);
    draw(ctx, { pose: Array.from({ length: 33 }, (_, j) => ({ x: segment.xy[(at * 33 + j) * 2] / 10000, y: segment.xy[(at * 33 + j) * 2 + 1] / 10000, visibility: 1 })), time: segment.t[at], place: p => [p.x, p.y] });
    assert.equal(words.length, 1, `${view}: ${words}`);
    console.log(`  ${id} ${view}: "${words[0]}", depth ${v.reps[0].depth}`);
  }
});

// ── Drafts waiting for the coach ──────────────────────────
const DRAFTS = JSON.parse(fs.readFileSync(new URL('../../backend/drafts/batch-01.json', import.meta.url), 'utf8')).drafts;
test('every draft with camera rules is counted, and can be recorded once approved', () => {
  const POSES = { ...Object.fromEntries(Object.entries(CASES).map(([id, [poses]]) => [id, poses])), squat: { anterior: squatFront, lateral: squatSide }, 'single-arm-row': { lateral: (k, o, s) => rowPose(s)(k, o) }, 'barbell-deadlift': { lateral: (k, o) => squatSide(k, { knee: 95, lean: 58, ...o }) } };
  const coached = DRAFTS.filter(d => d.like);
  assert.equal(coached.length, 88);
  for (const { like, exercise } of coached) {
    assert.equal(canRecord(exercise), !!exercise.dose.reps, exercise.id);
    if (!exercise.dose.reps) continue;
    const same = DRAFTS.find(d => d.exercise.id === like)?.exercise ?? file(like), poses = POSES[exercise.id] ?? (!!same.dose.each_side === !!exercise.dose.each_side ? POSES[like] : null);
    if (!poses) { // it has checks of its own, so the body in its demo is the coach
      const sides = exercise.dose.each_side ? ['left', 'right'] : ['left'], named = s => forSide(exercise, exercise.dose.each_side ? s : null), done = (s, how) => exercise.guide.views.map(view => ({ step: { exercise: named(s), view, side: exercise.dose.each_side ? s : null }, result: follow(exercise, view, { side: s, ...how }).result }));
      const record = draftFrom(exercise, done('left', { record: true }), {});
      assert.ok(record && readReference(JSON.parse(JSON.stringify(record))), exercise.id);
      for (const s of sides) for (const view of exercise.guide.views) { const { result } = follow(exercise, view, { side: s, reference: referenceFor(record, view) }); assert.deepEqual([result.reps.length, result.faults], [4, {}], `${exercise.id} ${view} ${s}`); }
      continue;
    }
    const views = exercise.guide.views, record = draftFrom(exercise, doWorkout(exercise, poses, 'left', {}, { record: true }), {});
    assert.ok(record && readReference(JSON.parse(JSON.stringify(record))), exercise.id);
    for (const s of exercise.dose.each_side ? ['left', 'right'] : ['left']) {
      const done = doWorkout(exercise, poses, s, {}, { reference: record });
      assert.deepEqual(done.map(d => [d.result.reps.length, d.result.faults, d.result.compared]), views.map(() => [3, {}, true]), `${exercise.id} ${s}`);
    }
  }
});
