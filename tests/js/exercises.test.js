import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { problemsIn } from '../../static/exercises/schema.js';
import { createCoach, roundsOf } from '../../static/exercises/coach.js';
import { DEFAULT_THRESHOLDS as limits } from '../../static/analysis/thresholds.js';
import { LM } from '../../static/analysis/joint_angles.js';
import { poseScene } from '../../static/demos/scenes.js';

const DIR = new URL('../../static/exercises/library/', import.meta.url);
const load = id => JSON.parse(fs.readFileSync(new URL(`${id}.json`, DIR), 'utf8'));
const { exercises: index } = load('index');
const [squat, plank, stretch] = ['squat', 'plank', 'hip-flexor-stretch'].map(load);

test('every exercise file is valid, and the list matches the files', () => {
  assert.deepEqual(fs.readdirSync(DIR).filter(f => f !== 'index.json').sort(), index.map(e => `${e.id}.json`).sort());
  const findings = ['analysis/compensation.js', 'analysis/aggregator.js', 'analysis/overhead.js', 'spine/back_ratings.js']
    .map(f => fs.readFileSync(new URL(`../../static/${f}`, import.meta.url), 'utf8')).join('');
  for (const entry of index) {
    const ex = load(entry.id), { id, version, name, summary, coaching } = ex;
    assert.deepEqual(problemsIn(ex), [], id);
    assert.deepEqual({ id, version, name, summary, coaching }, entry);
    for (const other of [...ex.planning.easier, ...ex.planning.harder]) assert.ok(index.some(e => e.id === other), `${id} links to ${other}`);
    for (const f of ex.planning.helps) assert.ok(findings.includes(f), `${id}: "${f}" is not a finding`);
  }
});

test('bad exercise files are refused', () => {
  const broken = (from, change) => { const ex = structuredClone(from); change(ex); return problemsIn(ex); };
  for (const [from, change] of [
    [squat, e => { e.format = 2; }], [squat, e => { e.id = '../secret'; }], [squat, e => { delete e.guide.safety; }],
    [squat, e => { e.planning.equipment = ['trampoline']; }], [squat, e => { e.dose.seconds = 30; }], [squat, e => { e.dose.reps = 1e9; }],
    [squat, e => { e.tracking.faults[0].measure = 'wrist_angle'; }], [squat, e => { e.tracking.faults[0].over = 'no_such_limit'; }],
    [squat, e => { e.tracking.faults[0].over = 'constructor'; }], [squat, e => { e.tracking.faults[0].measure = 'toString'; }],
    [squat, e => { e.tracking.reps.lateral.measure = 'hip_drop'; }], [squat, e => { delete e.tracking.reps.anterior; }],
    [squat, e => { e.tracking.reps.anterior.up_at = 0.5; }], [squat, e => { e.tracking.faults[1].id = 'knees-in'; }],
    [squat, e => { e.tracking.faults[0].now = 'far too many words to say during a rep'; }], [squat, e => { e.tracking.faults[3].now = 'Lower'; }], [squat, e => { e.tracking.faults = null; }], [squat, e => { e.tracking.faults = [null]; }], [squat, e => { e.tracking = 'x'; }],
    [plank, e => { e.tracking.position = []; }], [plank, e => { e.tracking.faults[0].during = 'bottom'; }],
    [stretch, e => { e.prompts[0].at_s = 99; }], [stretch, e => { e.guide.demo.poses[0].head = ['0"/><script>', 0]; }], [stretch, e => { e.guide.demo.poses[1].trunk.pop(); }],
  ]) assert.ok(broken(from, change).length > 0, change.toString());
  for (const junk of [null, 'x', [], {}, { format: 1 }]) assert.ok(problemsIn(junk).length > 0);
});

// ── Simulated people. Units are cm, y up, then scaled into the picture ──
const rad = d => (d * Math.PI) / 180;
function place(points, side) {
  const l = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.95 }));
  for (const [name, left, right] of points) for (const [s, p] of [['LEFT', left], ['RIGHT', right]]) {
    l[LM[`${s}_${name}`]] = { x: 0.5 + p[0] * 0.0045, y: 0.95 - p[1] * 0.0045, z: side ? (s.toLowerCase() === side ? -0.2 : 0.2) : 0, visibility: 0.95 };
  }
  return l;
}
/** k: 0 standing, 1 at the bottom. cave moves the knees inward by that many cm. */
function squatFront(k, { depth = 45, cave = 0 } = {}) {
  const hip = 89 - depth * k, both = (x, y) => [[x, y], [-x, y]];
  return place([['ANKLE', ...both(14, 4)], ['HEEL', ...both(14, 0)], ['FOOT_INDEX', ...both(17, 0)], ['KNEE', ...both(13 + 3 * k - cave * k, 46 - 3 * k)], ['HIP', ...both(12, hip)],
    ['SHOULDER', ...both(18, hip + 50 - 8 * k)], ['ELBOW', ...both(24, hip + 25)], ['WRIST', ...both(24, hip + 10)], ['EAR', ...both(6, hip + 70 - 8 * k)]]);
}
function squatSide(k, { knee = 85, lean = 40, heel = 0 } = {}) {
  const bend = (180 - knee) * k, shin = bend * 0.35, thigh = bend - shin, same = p => [p, [p[0] + 1, p[1]]];
  const kn = [42 * Math.sin(rad(shin)), 4 + 42 * Math.cos(rad(shin))], hip = [kn[0] - 43 * Math.sin(rad(thigh)), kn[1] + 43 * Math.cos(rad(thigh))], a = rad(lean * k);
  const sh = [hip[0] + 50 * Math.sin(a), hip[1] + 50 * Math.cos(a)];
  return place([['ANKLE', ...same([0, 4])], ['HEEL', ...same([-4, heel * k])], ['FOOT_INDEX', ...same([14, 0])], ['KNEE', ...same(kn)], ['HIP', ...same(hip)], ['SHOULDER', ...same(sh)],
    ['ELBOW', ...same([sh[0] + 20, sh[1] - 15])], ['WRIST', ...same([sh[0] + 40, sh[1] - 10])], ['EAR', ...same([sh[0] + 5, sh[1] + 18])]], 'left');
}
function plankPose(sag = 0, up = true) {
  const same = p => [p, [p[0], p[1] + 1]], h = up ? 34 : 6;
  return place([['SHOULDER', ...same([52, h])], ['ELBOW', ...same([54, 4])], ['WRIST', ...same([78, 3])], ['HIP', ...same([3, (h + 11) / 2 + 2 - sag])], ['KNEE', ...same([-40, (h + 11) / 2 - 5 - sag / 2])],
    ['ANKLE', ...same([-81, 11])], ['HEEL', ...same([-86, 6])], ['FOOT_INDEX', ...same([-77, 0])], ['EAR', ...same([66, h + 6])]], 'left');
}

/** Stand still for 1.5 s, then one entry of `reps` every 2.6 s. */
function doReps(view, pose, reps, exercise = squat) {
  const coach = createCoach(exercise, { view, limits }), said = [], saidAt = [];
  let last;
  for (let t = 0; t < 1500 + reps.length * 2600 + 500; t += 33) {
    const i = Math.min(reps.length - 1, Math.floor((t - 1500) / 2600)), moving = t >= 1500 && t < 1500 + reps.length * 2600;
    last = coach.update(pose(moving ? (1 - Math.cos((((t - 1500) % 2600) / 2600) * 2 * Math.PI)) / 2 : 0, reps[Math.max(0, i)]), t);
    if (last.say) { said.push(last.say); saidAt.push([t, last.say]); }
    if (last.phase === 'done') break;
  }
  return { ...coach.finish(), said, saidAt, phase: last.phase };
}

test('counts good squats from both views without inventing faults', () => {
  for (const [view, pose] of [['anterior', squatFront], ['lateral', squatSide]]) {
    const r = doReps(view, pose, Array(8).fill({}));
    assert.equal(r.reps.length, 8, view);
    assert.equal(r.phase, 'done');
    assert.deepEqual(r.faults, {}, view);
    assert.deepEqual(r.said, ['Go. Slow, controlled squats.', 'one', 'two', 'three', 'four', 'five', 'six', 'seven. One more.', 'eight']);
    assert.deepEqual(r.exercise, { id: 'squat', version: squat.version });
  }
});

test('a fault is mentioned while it is happening, then praised once fixed', () => {
  const cave = doReps('anterior', squatFront, [{}, { cave: 8 }, { cave: 8 }, { cave: 8 }, {}, {}]);
  assert.deepEqual(cave.reps.map(r => r.faults.length), [0, 1, 1, 1, 0, 0]);
  assert.deepEqual(cave.said.slice(1), ['one', 'Knees out', 'two', 'three', 'Knees out', 'four', 'five. Better.', 'six']);
  assert.equal(cave.focus, 'knees-in');
  const [start, bottom] = [1500 + 2600, 1500 + 2600 * 1.5], at = cave.saidAt.find(([, s]) => s === 'Knees out')[0];
  assert.ok(at > start && at < bottom + 300, `said ${at - bottom} ms from the bottom`);

  for (const [change, words, id] of [[{ lean: 70 }, 'Chest up', 'chest-down'], [{ heel: 32 }, 'Heels down', 'heels-up']]) {
    const r = doReps('lateral', squatSide, [change, {}]);
    assert.deepEqual([r.faults, r.said.slice(1), r.focus], [{ [id]: 1 }, [words, 'one', 'two. Better.'], undefined]);
  }
  const two = doReps('lateral', squatSide, [{ lean: 70, heel: 32 }]);
  assert.equal(two.said.length, 3, 'one correction per rep');
  assert.equal(two.reps[0].faults.length, 2, 'both are recorded');
});

test('fixing it straight away counts as fixed', () => {
  let told = false;
  const listening = (k, o) => squatFront(k, { cave: o.cave && !told ? 8 : 0, depth: 45 });
  const coach = createCoach(squat, { view: 'anterior', limits }), said = [];
  for (let t = 0, fixAt = Infinity; t < 1500 + 3600; t += 33) {
    const s = coach.update(listening(t < 1500 ? 0 : Math.max(0, Math.sin(((t - 1500) / 3000) * Math.PI)), { cave: true }), t);
    if (s.say) said.push(s.say);
    if (s.say === 'Knees out') fixAt = t + 300;
    if (t > fixAt) told = true;
  }
  assert.deepEqual(said.slice(1), ['Knees out', 'one. Better.']);
  assert.deepEqual([coach.finish().faults, coach.finish().reps[0].fixed], [{}, 'knees-in']);
});

test('depth is judged after the rep', () => {
  for (const [view, pose, change, id] of [['anterior', squatFront, { depth: 16 }, 'shallow-front'], ['lateral', squatSide, { knee: 107 }, 'shallow-side']]) {
    const r = doReps(view, pose, [change, {}]);
    assert.deepEqual([r.faults, r.said.slice(1)], [{ [id]: 1 }, ["1. A little lower, if it's comfortable.", 'two. Better.']]);
  }
});

test('camera jitter does not cause corrections', () => {
  let seed = 7;
  const random = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  const noise = () => Math.sqrt(-2 * Math.log(random())) * Math.cos(2 * Math.PI * random()) * 0.0045; // 1 cm
  const shaky = pose => (k, o) => pose(k, o).map(l => ({ ...l, x: l.x + noise(), y: l.y + noise() }));
  for (const [view, pose] of [['anterior', squatFront], ['lateral', squatSide]]) for (let i = 0; i < 6; i++) {
    const r = doReps(view, shaky(pose), Array(8).fill({}));
    assert.equal(r.reps.length, 8);
    assert.ok(!r.said.some(s => /out|down|Chest|lower/.test(s)), `${view}: ${r.said}`);
  }
});

test('a dip that is too small is mentioned but not counted', () => {
  const r = doReps('anterior', squatFront, [{}, { depth: 9 }, {}]);
  assert.equal(r.reps.length, 2);
  assert.equal(r.said.filter(s => /Not low enough/.test(s)).length, 1);
});

test('waits for the right position before starting', () => {
  const ask = (pose, exercise, view) => createCoach(exercise, { view, limits }).update(pose, 0).message;
  assert.equal(ask(null, squat, 'anterior'), 'Step fully into frame');
  assert.equal(ask(squatSide(0), squat, 'anterior'), 'Turn to face the camera');
  assert.equal(ask(squatFront(0), squat, 'lateral'), 'Turn side-on to the camera');
  assert.equal(ask(squatSide(1), squat, 'lateral'), 'Stand up tall');
  assert.equal(ask(squatSide(0), plank, 'lateral'), 'Get into your plank');
});

function hold(poseAt, ms = 40000) {
  const coach = createCoach(plank, { view: 'lateral', limits }), said = [];
  let s, t = 0;
  for (; t < ms; t += 33) { s = coach.update(poseAt(t), t); if (s.say) said.push(s.say); if (s.phase === 'done') break; }
  return { ...coach.finish(), said, phase: s.phase, t };
}
test('a hold is timed, corrected and ended', () => {
  const good = hold(() => plankPose());
  assert.deepEqual([good.phase, good.held, good.faults], ['done', 20, {}]);
  assert.deepEqual(good.said, ['Go. Hold it there.', 'Ten seconds left.']);

  const sagging = hold(t => plankPose(t > 5000 && t < 9000 ? 18 : 0));
  assert.deepEqual(sagging.faults, { 'hips-low': 1 });
  assert.equal(sagging.said.filter(s => s === 'Lift your hips a little.').length, 1);
  assert.equal(sagging.said.filter(s => s === 'Better.').length, 1);
  assert.deepEqual(hold(t => plankPose(t > 5000 && t < 9000 ? -18 : 0)).faults, { 'hips-high': 1 });

  const early = hold(t => plankPose(0, t < 9000));
  assert.equal(early.phase, 'done');
  assert.ok(early.held >= 7 && early.held <= 8, early.held);
  assert.equal(hold(t => (t > 6000 && t < 8000 ? null : plankPose())).held, 20, 'lost for a moment');
  assert.equal(hold(t => plankPose(0, t < 2500 || t > 6000)).held, 20, 'a false start begins again');
});

test('a guided stretch runs on time alone, for each side', () => {
  assert.deepEqual(roundsOf(stretch.dose).map(r => [r.set, r.side, r.rest_s]), [[1, 'left', 0], [1, 'right', 8], [2, 'left', 15], [2, 'right', 8]]);
  const coach = createCoach(stretch, { side: 'right' }), said = [];
  let s, t = 5000;
  do { s = coach.update(null, t); if (s.say) said.push([Math.round((t - 5000) / 1000), s.say]); t += 100; } while (s.phase !== 'done');
  assert.equal(t - 100 - 5000, 30000);
  assert.deepEqual(said, [[0, 'Kneel on your right knee and ease your hips forward.'], [10, 'Squeeze your right buttock and keep breathing.'], [25, 'Five more seconds.']]);
  assert.equal(coach.finish().held, 30);
});

test('a demo made from poses keeps limbs the same length', () => {
  const [a, b] = stretch.guide.demo.poses, length = (p, l, i) => Math.hypot(p[l][i][0] - p[l][i + 1][0], p[l][i][1] - p[l][i + 1][1]);
  for (const l of ['trunk', 'nearArm', 'nearLeg', 'farLeg']) for (let i = 0; i + 1 < a[l].length; i++) assert.ok(Math.abs(length(a, l, i) - length(b, l, i)) < 3, `${l} ${i}`);
  const scene = poseScene(stretch.guide.demo);
  assert.notEqual(scene.draw(0), scene.draw(scene.still));
  assert.ok(!/NaN|undefined/.test(scene.draw(1)));
});
