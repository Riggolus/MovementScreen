import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { landmarksAt, startOf } from '../helpers/demo_people.js';
import { createWorkout } from '../../static/exercises/workout.js';
import { isDemo } from '../../static/exercises/schema.js';
import { exerciseScene } from '../../static/demos/scenes.js';
import { createReplayRecorder } from '../../static/replay/replay_data.js';
import { DEFAULT_THRESHOLDS as limits } from '../../static/analysis/thresholds.js';
import { demoFrom } from '../../static/reference/demo_from.js';
import { draftFrom, readReference, recordingOf, recordingViews, withDemo } from '../../static/reference/reference.js';

const read = path => JSON.parse(fs.readFileSync(new URL(`../../${path}`, import.meta.url), 'utf8'));
const DRAFTS = read('backend/drafts/batch-01.json').drafts.map(d => d.exercise), find = id => DRAFTS.find(e => e.id === id) ?? read(`static/exercises/library/${id}.json`);
const LIMBS = ['trunk', 'nearArm', 'farArm', 'nearLeg', 'farLeg'], ASPECT = 1.2;

/** A coach who moves like the drawn demo, filmed from every view, with the camera's usual wobble. */
function record(exercise, { side = null, moves = exercise.guide.demo, wobble = 0.006, seconds = moves.seconds, front = null } = {}) {
  let seed = 3;
  const shake = () => { seed = (seed * 16807) % 2147483647; return (seed / 2147483647 - 0.5) * wobble; };
  const views = recordingViews(exercise), workout = createWorkout([{ exercise: recordingOf(exercise), views, record: true, side }], limits), recorder = createReplayRecorder(), n = moves.poses.length, start = startOf({ ...exercise, guide: { demo: moves } });
  let set = -1, from = null, resting = false;
  for (let t = 0; t < 200000 && workout.done.length < views.length; t += 50) {
    const { view } = workout.step;
    if (workout.done.length !== set && !resting) { set = workout.done.length; from = null; recorder.startSegment({ aspect: ASPECT, mirrored: false, set }); }
    const p = from === null ? 0 : Math.max(0, t - from) / 1000 / seconds, place = n === 2 ? (1 - Math.cos(p * 2 * Math.PI)) / 2 * 0.999 : start + p * n;
    const l = landmarksAt(view === 'anterior' && front ? front : moves, view, side ?? 'right', place).map(q => ({ ...q, x: q.x + shake(), y: q.y + shake() }));
    if (!resting) recorder.add(t, l.map(q => ({ ...q, x: q.x / ASPECT })));
    const s = workout.tick(l, t, ASPECT);
    resting = s.mode === 'rest';
    if (!resting && s.started && from === null) from = t + 400;
  }
  return draftFrom(exercise, workout.done, { segments: recorder.finish().segments });
}
/** How far the worst joint is from the drawn movement, wherever that is closest, apart from where they stand. */
function furthest(mine, drawn) {
  const points = p => LIMBS.flatMap(l => p[l]), apart = (a, b) => {
    const shift = [0, 1].map(k => a.reduce((s, q, i) => s + q[k] - b[i][k], 0) / a.length);
    return Math.max(...a.map((q, i) => Math.hypot(q[0] - b[i][0] - shift[0], q[1] - b[i][1] - shift[1])));
  };
  const n = drawn.poses.length, path = drawn.poses.flatMap((p, i) => Array.from({ length: 12 }, (_, k) => points(p).map((q, j) => q.map((v, a) => v + (points(drawn.poses[(i + 1) % n])[j][a] - v) * k / 12))));
  return Math.max(...mine.poses.map(p => Math.min(...path.map(q => apart(points(p), q)))));
}

const TRIAL = { 'reverse-lunge': ['left', 'right'], 'push-up': [null], 'bent-over-row': [null] };
for (const [id, sides] of Object.entries(TRIAL)) test(`${id}: recording the demo gives the same demo back`, () => {
  for (const side of sides) {
    const e = find(id), draft = record(e, { side }), { demo, front, problem } = demoFrom(draft, e), drawn = e.guide.demo;
    assert.equal(problem, undefined);
    assert.ok(isDemo(demo), 'it can be saved');
    assert.ok(furthest(demo, drawn) < 8, `${furthest(demo, drawn)} cm`);
    assert.ok(Math.abs(demo.seconds - drawn.seconds) < 0.6, `at the coach's speed: ${demo.seconds}`);
    assert.equal(front, id !== 'push-up', 'a push-up is only recorded from the side');
    assert.ok(demo.poses.every(p => LIMBS.every(l => p[l].every(q => q[1] <= 0))), 'nothing below the floor');
    for (const view of ['lateral', 'anterior', 'angle']) for (const t of [0, demo.seconds / 2]) assert.doesNotMatch(exerciseScene(demo, { view, side }).draw(t), /NaN|undefined/);
    // Kept with the rest of the recording
    const kept = readReference(JSON.parse(JSON.stringify({ ...draft, demo })));
    assert.deepEqual(kept.demo, demo);
    assert.equal(!!kept.extra, id === 'bent-over-row');
  }
});

test('limbs keep their length, planted hands and feet stay put, and the loop has no jump', () => {
  for (const id of Object.keys(TRIAL)) {
    const e = find(id), { demo } = demoFrom(record(e, { side: e.dose.each_side ? 'left' : null, wobble: 0.015 }), e);
    for (const [i, p] of demo.poses.entries()) {
      const w = demo.wide[i], bone = (l, a, b) => Math.hypot(p[l][b][0] - p[l][a][0], p[l][b][1] - p[l][a][1], demo.wide && id !== 'push-up' ? w[l][b] - w[l][a] : 0);
      for (const l of ['nearLeg', 'farLeg']) assert.ok(Math.abs(bone(l, 0, 1) - 43) < 0.5 && Math.abs(bone(l, 1, 2) - 42) < 0.5, `${id} ${l}`);
      for (const l of ['nearArm', 'farArm']) assert.ok(Math.abs(bone(l, 0, 1) - 29) < 0.5 && Math.abs(bone(l, 1, 2) - 25) < 0.5, `${id} ${l}`);
    }
    const spread = (l, i) => Math.max(...[0, 1].map(k => { const v = demo.poses.map(p => p[l][i][k]); return Math.max(...v) - Math.min(...v); }));
    assert.ok(spread('nearLeg', 2) < 1, `${id} front foot`);
    if (id === 'push-up') assert.ok(spread('nearArm', 2) < 1, 'hands');
    const far = (a, b) => Math.max(...LIMBS.flatMap(l => a[l].map((q, i) => Math.hypot(q[0] - b[l][i][0], q[1] - b[l][i][1])))), steps = demo.poses.map((p, i) => far(p, demo.poses[(i + 1) % demo.poses.length]));
    assert.ok(Math.max(...steps) < 25, `${id} ${steps}`);
  }
});

test("the coach's own way of moving is what's shown", () => {
  const e = find('bent-over-row'), wider = { ...e.guide.demo, wide: { nearLeg: [9, 20, 28, 32], farLeg: [-9, -20, -28, -32] } };
  const usual = demoFrom(record(e), e).demo, wide = demoFrom(record(e, { moves: wider }), e).demo, feet = d => d.wide[3].nearLeg[2];
  assert.ok(feet(wide) > feet(usual) + 8, `a wider stance: ${feet(usual)} and ${feet(wide)}`);
  assert.ok(demoFrom(record(e, { seconds: 6 }), e).demo.seconds > usual.seconds + 1.5, 'slower');
  assert.deepEqual(usual.hold, e.guide.demo.hold, 'the weights follow the hands');
});

test('a front view of something else is left out, and the drawn demo stays when there is nothing to go on', () => {
  const e = find('bent-over-row'), draft = record(e, { front: find('dumbbell-squat').guide.demo }), made = demoFrom(draft, e);
  assert.equal(made.front, false);
  assert.ok(furthest(made.demo, e.guide.demo) < 7);
  assert.match(demoFrom({ ...draft, views: { lateral: { ...draft.views.lateral, replay: undefined } } }, e).problem, /from the side/);
  assert.match(demoFrom(draft, find('box-squat')).problem, /chair/);
  const bad = readReference(JSON.parse(JSON.stringify({ ...draft, demo: { ...made.demo, wide: [] } })));
  assert.ok(bad && !('demo' in bad), 'a damaged demo does not lose the recording');
});

test("the published demo replaces the drawn one, and a newer one replaces that", () => {
  const e = find('push-up'), [a, b] = [1, 2].map(seconds => ({ demo: { seconds } })), first = withDemo(e, a), second = withDemo(first, b);
  assert.deepEqual([first.guide.demo.seconds, second.guide.demo.seconds], [1, 2]);
  assert.equal(second.guide.drawn, e.guide.demo);
  assert.equal(withDemo(second, null).guide.demo, e.guide.demo);
  assert.equal(withDemo(e, null), e);
});

test('the view that is only for the demo waits for them, then goes by time', () => {
  assert.deepEqual([...Object.keys(TRIAL), 'squat'].map(id => recordingViews(find(id))), [['anterior', 'lateral'], ['lateral'], ['lateral', 'anterior'], ['anterior', 'lateral']]);
});
