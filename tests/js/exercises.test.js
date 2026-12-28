import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { problemsIn } from '../../static/exercises/schema.js';
import { createCoach, roundsOf } from '../../static/exercises/coach.js';
import { DEFAULT_THRESHOLDS as limits } from '../../static/analysis/thresholds.js';
import { LM } from '../../static/analysis/joint_angles.js';
import { createWorkout, stepsOf, reportOf, minutesOf, STARTER } from '../../static/exercises/workout.js';
import { recordOf, readWorkout, totalsOf, comparison, workoutsHtml } from '../../static/exercises/history.js';
import { backLine } from '../../static/exercises/back_log.js';
import { poseScene, exerciseScene } from '../../static/demos/scenes.js';

const DIR = new URL('../../static/exercises/library/', import.meta.url);
const load = id => JSON.parse(fs.readFileSync(new URL(`${id}.json`, DIR), 'utf8'));
const { exercises: index } = load('index');
const [squat, plank, stretch, hinge, bridge, split, row, pushUp, sidePlank, goblet, romanian, singleLeg, kneePushUp, press] = ['squat', 'plank', 'hip-flexor-stretch', 'hip-hinge', 'glute-bridge', 'split-squat', 'single-arm-row', 'push-up', 'side-plank', 'goblet-squat', 'romanian-deadlift', 'single-leg-deadlift', 'knee-push-up', 'overhead-press'].map(load);
/** No exercise in the library is timer-only at the moment, but the format allows it. */
const timerOnly = structuredClone(stretch);
delete timerOnly.tracking;
Object.assign(timerOnly, { coaching: 'guided', prompts: [{ at_s: 0, say: 'Kneel on your {side} knee, {other_side} foot in front.' }, ...stretch.prompts] });

test('every exercise file is valid, and the list matches the files', () => {
  assert.deepEqual(fs.readdirSync(DIR).filter(f => f !== 'index.json').sort(), index.map(e => `${e.id}.json`).sort());
  const findings = ['analysis/compensation.js', 'analysis/aggregator.js', 'analysis/overhead.js', 'spine/back_ratings.js']
    .map(f => fs.readFileSync(new URL(`../../static/${f}`, import.meta.url), 'utf8')).join('');
  for (const entry of index) {
    const ex = load(entry.id), { id, version, name, summary, coaching, planning: { phase, pattern } } = ex;
    assert.deepEqual(problemsIn(ex), [], id);
    assert.deepEqual({ id, version, name, summary, coaching, phase, pattern }, entry);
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
    [squat, e => { e.tracking.faults[0].now = 'far too many words to say during a rep'; }], [squat, e => { e.tracking.faults.at(-1).now = 'Lower'; }], [squat, e => { e.tracking.faults = null; }], [squat, e => { e.tracking.faults = [null]; }], [squat, e => { e.tracking = 'x'; }],
    [squat, e => { e.tracking.faults[1].unless = 'shift-left'; }], [squat, e => { e.planning.phase = 'later'; }], [row, e => { e.planning.equipment = [['dumbbell', 'sofa']]; }], [row, e => { e.tracking.back = 'always'; }], [split, e => { e.tracking.faults[0].measure = 'knee_cave_{other}'; }], [plank, e => { e.tracking.back = 'bottom'; }], [squat, e => { e.tracking.faults[0].over = '--knee_valgus_mild'; }], [plank, e => { e.tracking.position = []; }], [plank, e => { e.tracking.faults[0].during = 'bottom'; }],
    [stretch, e => { e.prompts[0].at_s = 99; }], [stretch, e => { e.guide.demo.poses[0].head = ['0"/><script>', 0]; }], [stretch, e => { e.guide.demo.poses[1].trunk.pop(); }],
  ]) assert.ok(broken(from, change).length > 0, change.toString());
  assert.deepEqual(problemsIn(timerOnly), []);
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
function squatFront(k, { depth = 45, cave = 0, only = null, shift = 0, lean = 0 } = {}) {
  const hip = 89 - depth * k, both = (x, y, dx = 0) => [[x + dx, y], [-x + dx, y]], s = shift * k, top = s + lean * k;
  const knee = side => 13 + 3 * k + s / 2 * (side === 'left' ? 1 : -1) - (!only || only === side ? cave * k : 0);
  return place([['ANKLE', ...both(14, 4)], ['HEEL', ...both(14, 0)], ['FOOT_INDEX', ...both(17, 0)], ['KNEE', [knee('left'), 46 - 3 * k], [-knee('right'), 46 - 3 * k]], ['HIP', ...both(12, hip, s)],
    ['SHOULDER', ...both(18, hip + 50 - 8 * k, top)], ['ELBOW', ...both(24, hip + 25, top)], ['WRIST', ...both(24, hip + 10, top)], ['EAR', ...both(6, hip + 70 - 8 * k, top)]]);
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

/** Kneeling on the `side` knee with that side nearest. hips: how far they are in front of the knee; lean: chest forward. */
function kneelPose(side, { hips = 22, lean = 2, front = true } = {}) {
  const hip = [hips, 4 + Math.sqrt(43 * 43 - hips * hips)], sh = [hip[0] + 50 * Math.sin(rad(lean)), hip[1] + 50 * Math.cos(rad(lean))], same = p => [p, [p[0] + 1, p[1]]];
  const legs = (near, far) => (side === 'left' ? [near, far] : [far, near]);
  return place([['HIP', ...same(hip)], ['KNEE', ...legs([0, 4], front ? [50, 46] : [2, 4])], ['ANKLE', ...legs([-42, 5], front ? [44, 5] : [-40, 5])], ['HEEL', ...same([-46, 8])], ['FOOT_INDEX', ...same([-50, 0])],
    ['SHOULDER', ...same(sh)], ['ELBOW', ...same([sh[0] + 5, sh[1] - 27])], ['WRIST', ...same([sh[0] + 25, sh[1] - 40])], ['EAR', ...same([sh[0] + 3, sh[1] + 18])]], side);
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

test('one-sided squat faults say which side', () => {
  for (const [change, id, now] of [
    [{ cave: 8, only: 'left' }, 'left-knee-in', 'Left knee out'], [{ cave: 8, only: 'right' }, 'right-knee-in', 'Right knee out'],
    [{ shift: 8 }, 'shift-left', 'Shift right'], [{ shift: -8 }, 'shift-right', 'Shift left'],
    [{ lean: 9 }, 'lean-left', 'Shoulders level'], [{ lean: -9 }, 'lean-right', 'Shoulders level'],
  ]) {
    const r = doReps('anterior', squatFront, [{}, change, {}]);
    assert.deepEqual([r.faults, r.said.slice(1)], [{ [id]: 1 }, ['one', now, 'two', 'three. Better.']], id);
  }
  // Someone who always stands a little crooked isn't corrected for it
  const crooked = doReps('anterior', (k, o) => squatFront(k, o).map((l, i) => (i <= 22 ? { ...l, x: l.x + 0.03 } : l)), [{}, {}]);
  assert.deepEqual(crooked.faults, {});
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
  assert.equal(ask(squatSide(0), squat, 'anterior'), 'Turn to face the phone');
  assert.equal(ask(squatFront(0), squat, 'lateral'), 'Turn side-on to the phone');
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
  assert.deepEqual([early.phase, early.held], ['done', 8]);
  assert.equal(hold(t => (t > 6000 && t < 8000 ? null : plankPose())).held, 20, 'lost for a moment');
  const rested = hold(t => plankPose(0, t < 6000 || t > 10000));
  assert.ok(rested.held === 20 && rested.t > 24000, 'the clock waits while they are down');
});

test('a plank starts whatever share of the picture it fills', () => {
  for (const aspect of [9 / 16, 3 / 4, 16 / 9]) for (const fill of [0.6, 0.8, 0.95]) {
    const k = (fill * aspect) / (164 * 0.0045), pose = plankPose().map(l => ({ ...l, x: aspect / 2 + (l.x - 0.5 + 0.045) * k, y: 0.8 + (l.y - 0.95) * k }));
    const coach = createCoach(plank, { view: 'lateral', limits });
    let s;
    for (let t = 0; t < 1500; t += 33) s = coach.update(pose, t, aspect);
    assert.equal(s.phase, 'work', `${aspect} ${fill}: ${s.message}`);
  }
});

test('a plank is coached with the feet out of the picture', () => {
  const cut = (sag, edge) => plankPose(sag).map(l => ({ ...l, x: l.x - edge, visibility: l.x - edge < 0 ? 0.25 : 0.6 }));
  for (const edge of [0.15, 0.25]) { // past the ankles, then most of the way up the shins
    const run = poseAt => { const c = createCoach(plank, { view: 'lateral', limits }); let s; for (let t = 0; t < 30000; t += 33) { s = c.update(poseAt(t), t, 3 / 4); if (s.phase === 'done') break; } return c.finish(); };
    const good = run(() => cut(0, edge));
    assert.deepEqual([good.held, good.faults, good.timedOnly], [20, {}, undefined]);
    for (const [sag, id] of [[18, 'hips-low'], [-18, 'hips-high']]) assert.deepEqual(run(t => cut(t > 5000 && t < 9000 ? sag : 0, edge)).faults, { [id]: 1 });
  }
  const tooClose = createCoach(plank, { view: 'lateral', limits }).update(cut(0, 0.4), 0, 3 / 4).message;
  assert.equal(tooClose, 'I need to see you from your shoulders to your knees');
});

test('nobody has to walk back to the phone', () => {
  // A plank it can't make sense of is timed anyway, after asking for tracking to restart
  const coach = createCoach(plank, { view: 'lateral', limits }), said = [];
  let s, t = 0, retracks = 0;
  do { s = coach.update(plankPose(0, false), t); if (s.say) said.push(s.say); if (s.retrack) retracks++; t += 33; } while (s.phase !== 'done' && t < 90000);
  assert.ok(retracks >= 2 && retracks <= 4 && /just time it/.test(said[0]));
  assert.deepEqual([s.phase, coach.finish().held, coach.finish().timedOnly], ['done', 20, true]);
  // Time spent out of view doesn't count towards that
  const empty = createCoach(plank, { view: 'lateral', limits });
  for (let t = 0; t < 90000; t += 100) assert.equal(empty.update(null, t).phase, 'ready');
  // Stopping early ends the set
  const tired = createCoach(squat, { view: 'anterior', limits });
  for (t = 0; t < 60000; t += 33) { s = tired.update(squatFront(t > 1500 && t < 6700 ? (1 - Math.cos((((t - 1500) % 2600) / 2600) * 2 * Math.PI)) / 2 : 0), t); if (s.phase === 'done') break; }
  assert.deepEqual([tired.finish().reps.length, s.phase, s.say], [2, 'done', "I'll stop there, at two."]);
});

function stretchFor(side, poseAt) {
  const coach = createCoach(stretch, { view: 'lateral', side, limits }), said = [];
  let s, t = 0;
  for (; t < 45000; t += 33) { s = coach.update(poseAt(t), t); if (s.say) said.push(s.say); if (s.phase === 'done') break; }
  return { ...coach.finish(), said, phase: s.phase, message: s.message };
}
test('the kneeling stretch is positioned and corrected on each side', () => {
  for (const side of ['left', 'right']) {
    const good = stretchFor(side, () => kneelPose(side));
    assert.deepEqual([good.phase, good.held, good.faults, good.side], ['done', 30, {}, side]);
    assert.deepEqual(good.said, ['Good. Ease your hips forward and hold.', `Squeeze your ${side} buttock and keep breathing.`, 'Five more seconds.']);
    for (const [change, id] of [[{ hips: 3 }, 'hips-back'], [{ lean: 30 }, 'chest-forward'], [{ lean: -20 }, 'leaning-back']]) {
      const r = stretchFor(side, t => kneelPose(side, t > 5000 && t < 9000 ? change : {}));
      assert.deepEqual(r.faults, { [id]: 1 });
      assert.ok(r.said.includes('Better.'), id);
    }
  }
  const ask = (side, pose) => createCoach(stretch, { view: 'lateral', side, limits }).update(pose, 0).message;
  assert.equal(ask('left', kneelPose('right')), 'Turn around, so your left side is nearest the phone');
  assert.equal(ask('left', squatSide(0)), 'Kneel on your left knee');
  assert.equal(ask('left', kneelPose('left', { front: false })), 'Put your right foot flat in front of you');
});

test('a guided stretch runs on time alone, for each side', () => {
  assert.deepEqual(roundsOf(stretch.dose).map(r => [r.set, r.side, r.rest_s]), [[1, 'left', 0], [1, 'right', 8], [2, 'left', 15], [2, 'right', 8]]);
  const coach = createCoach(timerOnly, { side: 'right' }), said = [];
  let s, t = 5000;
  do { s = coach.update(null, t); if (s.say) said.push([Math.round((t - 5000) / 1000), s.say]); t += 100; } while (s.phase !== 'done');
  assert.equal(t - 100 - 5000, 30000);
  assert.deepEqual(said, [[0, 'Kneel on your right knee, left foot in front.'], [10, 'Squeeze your right buttock and keep breathing.'], [25, 'Five more seconds.']]);
  assert.equal(coach.finish().held, 30);
});

test('a demo made from poses keeps limbs the same length', () => {
  for (const ex of index.map(e => load(e.id)).filter(e => e.guide.demo.poses)) {
    const { poses } = ex.guide.demo, long = (p, l, i) => Math.hypot(p[l][i][0] - p[l][i + 1][0], p[l][i][1] - p[l][i + 1][1]);
    for (const p of poses) for (const l of ['trunk', 'nearArm', 'farArm', 'nearLeg', 'farLeg']) for (let i = 0; i + 1 < p[l].length; i++) assert.ok(Math.abs(long(p, l, i) - long(poses[0], l, i)) < 4, `${ex.id} ${l} ${i}`);
    const s = poseScene(ex.guide.demo);
    for (let t = 0; t < s.duration; t += 0.1) assert.ok(!/NaN|undefined/.test(s.draw(t)), ex.id);
  }
  const [a, b] = stretch.guide.demo.poses, length = (p, l, i) => Math.hypot(p[l][i][0] - p[l][i + 1][0], p[l][i][1] - p[l][i + 1][1]);
  for (const l of ['trunk', 'nearArm', 'nearLeg', 'farLeg']) for (let i = 0; i + 1 < a[l].length; i++) assert.ok(Math.abs(length(a, l, i) - length(b, l, i)) < 3, `${l} ${i}`);
  const scene = poseScene(stretch.guide.demo);
  assert.notEqual(scene.draw(0), scene.draw(scene.still));
  assert.ok(!/NaN|undefined/.test(scene.draw(1)));
});

test('a whole workout runs without touching the phone', () => {
  const files = { squat, plank, 'hip-flexor-stretch': stretch }, items = [['squat', { views: ['anterior', 'anterior', 'lateral'] }], ['plank'], ['hip-flexor-stretch']].map(([id, how]) => ({ exercise: files[id], ...how }));
  assert.equal(stepsOf(items).length, 3 + 3 + 4);
  const workout = createWorkout(items, limits), said = [], rests = [];
  let s, t = 0, began = null, key = null;
  for (; t < 900000; t += 50) {
    const { exercise, side, view } = workout.step;
    if (key !== s?.rest && s?.mode === 'rest') { rests.push(s.rest); key = s.rest; }
    began = s?.mode === 'work' && s.look === 'good' && /of 8/.test(s.message) ? began ?? t : null;
    const k = began === null ? 0 : (1 - Math.cos((((t - began) % 2600) / 2600) * 2 * Math.PI)) / 2;
    const pose = exercise.id === 'squat' && view === 'lateral' ? squatSide(k) : exercise.id === 'squat' ? squatFront(k, workout.done.length ? {} : { cave: 8, only: 'left' }) : exercise.id === 'plank' ? plankPose() : kneelPose(side);
    s = workout.tick(pose, t, Infinity, workout.wantsBack ? back(exercise.id === 'squat' ? 25 * k : 0) : null);
    if (s.say) said.push(s.say);
    if (s.mode === 'done') break;
  }
  assert.equal(s.mode, 'done', said.slice(-3).join(' | '));
  assert.deepEqual(workout.done.map(d => d.report.did), [...Array(3).fill('8 of 8 reps'), ...Array(3).fill('20 of 20 seconds'), ...Array(4).fill('30 of 30 seconds')]);
  assert.equal(rests.length, 9);
  const [first, second] = workout.done.map(d => d.report);
  assert.deepEqual([first.faults[0].name, first.faults[0].count, second.better], ['Left knee moved inward', 8, ['Left knee moved inward']]);
  assert.ok(said.includes('eight. Set done. Rest for 60 seconds. Next set: Push your left knee out over your toes.'));
  assert.ok(said.some(x => /Bodyweight squat done\. Rest for 40 seconds\. Next: Forearm plank\.$/.test(x)));
  assert.ok(said.some(x => /^Turn side-on to the phone\. Either side is fine\. Lie roughly side-on/.test(x)), 'explains the next exercise');
  assert.ok(said.some(x => /Switch to your right side\. Turn around/.test(x)));
  // The back is followed whenever they are side-on
  assert.ok(said.some(x => /For the next set, turn side-on to the phone\. Keep your arms/.test(x)));
  assert.deepEqual(workout.done.map(d => d.report.back), [null, null, 'Back rounded by 22° on the way down', ...Array(7).fill('Back kept its shape')]);
  const record = JSON.parse(JSON.stringify(recordOf('Test', workout.done, new Date('2026-01-02T10:00:00Z'))));
  assert.deepEqual(readWorkout(record), record);
  assert.deepEqual(totalsOf(record, 'squat').good, { reps: 16, of: 24 });
  assert.match(comparison(record, [record], 'plank'), /^Last time: longest 20 seconds\. Now: longest 20 seconds\.$/);
  assert.match(workoutsHtml([{ ...record, id: 1, name: '<img>' }]), /&#60;img&#62;/);
  assert.equal(recordOf('Test', []), null);
});

/** An outline bent by this much. */
function back(total) { return { curve: { total, lower: total / 2, upper: total / 2 }, points: Array.from({ length: 33 }, (_, i) => ({ u: 0.15 + (0.8 * i) / 32, d: 0.2 })), lean: 90 }; }

test('a back that sinks or rounds during a plank is mentioned', () => {
  const run = curve => {
    const c = createCoach(plank, { view: 'lateral', limits }), said = [];
    for (let t = 0; t < 40000; t += 33) { const s = c.update(plankPose(), t, 3 / 4, t % 66 ? null : back(curve(t))); if (s.say) said.push(s.say); if (s.phase === 'done') break; }
    return { ...c.finish(), said };
  };
  const steady = run(t => -20 + (t % 5));
  assert.deepEqual([steady.faults, steady.back.change], [{}, 0]);
  const sinking = run(t => (t > 8000 ? -40 : -20));
  assert.deepEqual([sinking.faults, sinking.back.change], [{ 'back-sinking': 1 }, -20]);
  assert.ok(sinking.said.includes('Your back is sinking. Tighten your stomach.'));
  assert.ok(run(t => (t > 8000 && t < 12000 ? 0 : -20)).said.includes('Better.'));
  // An arm in the way is reported, not guessed at
  const hidden = createCoach(plank, { view: 'lateral', limits });
  for (let t = 0; t < 40000; t += 33) if (hidden.update(plankPose(), t, 3 / 4, { reason: 'arm' }).phase === 'done') break;
  assert.match(backLine(hidden.finish().back), /an arm was in front/);
});

test('the bottom of a squat is reported even when the arms hide the back at the top', () => {
  const c = createCoach(squat, { view: 'lateral', limits });
  for (let t = 0; t < 30000; t += 33) { const k = t > 1500 ? (1 - Math.cos((((t - 1500) % 2600) / 2600) * 2 * Math.PI)) / 2 : 0; if (c.update(squatSide(k), t, 3 / 4, k > 0.6 ? back(20) : { reason: 'arm' }).phase === 'done') break; }
  assert.equal(backLine(c.finish().back), 'Back at the bottom: 20° rounded');
});

test('lying down is not a plank, and lying at a diagonal is fine', () => {
  const change = f => plankPose().map((l, i) => f(l, i));
  // Lying flat with the hands reaching towards the camera, as measured on video
  const flat = plankPose(0, false).map((l, i) => (i === LM.LEFT_WRIST || i === LM.RIGHT_WRIST ? { ...l, y: l.y + 0.09 } : l));
  const lying = createCoach(plank, { view: 'lateral', limits });
  for (let t = 0; t < 8000; t += 33) assert.equal(lying.update(flat, t, 3 / 4).phase, 'ready');
  // About 40 degrees off: shoulders 0.65 torso lengths apart
  const diagonal = change((l, i) => (i === LM.RIGHT_SHOULDER ? { ...l, x: l.x + 0.65 * 0.22 } : l)), c = createCoach(plank, { view: 'lateral', limits });
  let s; for (let t = 0; t < 30000; t += 33) { s = c.update(diagonal, t, 3 / 4); if (s.phase === 'done') break; }
  assert.deepEqual([s.phase, c.finish().held], ['done', 20]);
  // Tracking that slips for a frame now and then doesn't keep them waiting
  const slips = createCoach(plank, { view: 'lateral', limits });
  let started = null; for (let t = 0; t < 5000 && started === null; t += 33) if (slips.update(t % 660 === 0 ? null : plankPose(), t, 3 / 4).phase === 'work') started = t;
  assert.ok(started !== null && started < 1500, `${started}`);
});

test('a raised hand skips the rest, and a set can be compared with the one before', () => {
  const workout = createWorkout([{ exercise: plank }], limits);
  let s, t = 0;
  while (s?.mode !== 'rest') { s = workout.tick(plankPose(), t); t += 50; }
  const start = t, waving = squatFront(0).map((l, i) => (i === LM.LEFT_WRIST ? { ...l, y: 0.1 } : l));
  for (; t < start + 10000; t += 50) { s = workout.tick(waving, t); if (s.mode === 'work') break; }
  assert.ok(t - start > 3500 && t - start < 5000, `${t - start}`);
  const step = stepsOf([{ exercise: squat }])[0], result = f => ({ reps: [{ faults: [] }], faults: f });
  assert.equal(reportOf(step, result({ 'left-knee-in': 2 }), result({ 'left-knee-in': 5 })).faults[0].was, 5);
});

// ── The rest of the library, with simulated people ──
const both = p => [p, [p[0] + 1, p[1]]];
/** Reps of any exercise. pose(k, options) with k from 0 at the start to 1. */
function train(exercise, view, side, pose, reps) {
  const coach = createCoach(exercise, { view, side, limits }), said = [];
  let s;
  for (let t = 0; t < 1500 + reps.length * 3000 + 600; t += 33) {
    const i = Math.max(0, Math.min(reps.length - 1, Math.floor((t - 1500) / 3000)));
    s = coach.update(pose(t < 1500 || t > 1500 + reps.length * 3000 ? 0 : (1 - Math.cos((((t - 1500) % 3000) / 3000) * 2 * Math.PI)) / 2, reps[i]), t, 3 / 4);
    if (s.say) said.push(s.say);
    if (s.phase === 'done') break;
  }
  return { ...coach.finish(), said, message: s.message };
}
/** On their back, hips lifting from the floor to a straight line. */
function bridgePose(k, { top = 1, far = 0 } = {}) {
  const sh = [-50, 9], an = [46 + far, 6], hip = [mix(0, -4, k * top), mix(9, 28, k * top)];
  const d = Math.hypot(an[0] - hip[0], an[1] - hip[1]), h = Math.sqrt(Math.max(0, 43 * 43 - (d / 2) ** 2)), ux = (an[0] - hip[0]) / d, uy = (an[1] - hip[1]) / d;
  return place([['SHOULDER', ...both(sh)], ['ELBOW', ...both([-24, 5])], ['WRIST', ...both([0, 4])], ['HIP', ...both(hip)], ['KNEE', ...both([(hip[0] + an[0]) / 2 - uy * h, (hip[1] + an[1]) / 2 + ux * h])], ['ANKLE', ...both(an)], ['HEEL', ...both([an[0], 1])], ['FOOT_INDEX', ...both([an[0] + 14, 1])], ['EAR', ...both([-68, 10])]], 'left');
}
const mix = (a, b, k) => a + (b - a) * k;
function pushUpPose(k, { depth = 1, sag = 0 } = {}) {
  const sh = [48, mix(55, 15, k * depth)], hand = [50, 2], up = mix(0.05, 1.05, k * depth), elbow = [sh[0] - 29 * Math.sin(Math.acos(1 - Math.min(1, up))), sh[1] - 29 * (1 - up)];
  const on = f => [-81 + (sh[0] + 81) * f, 11 + (sh[1] - 11) * f], hip = on(0.63);
  return place([['SHOULDER', ...both(sh)], ['ELBOW', ...both(elbow)], ['WRIST', ...both(hand)], ['HIP', ...both([hip[0], hip[1] - sag * k])], ['KNEE', ...both(on(0.31))], ['ANKLE', ...both(on(0))], ['HEEL', ...both([-86, 6])], ['FOOT_INDEX', ...both([-77, 0])], ['EAR', ...both([sh[0] + 18, sh[1] + 5])]], 'left');
}
/** Bent over with the `side` arm nearest the phone. rise: how far the chest comes up with the weight. */
function rowPose(side) {
  return (k, { pull = 1, rise = 0 } = {}) => {
    const a = rad(65 - rise * k), hip = [-15, 80], sh = [hip[0] + 50 * Math.sin(a), hip[1] + 50 * Math.cos(a)], up = k * pull, ang = up * 1.6, e = [sh[0] - 29 * Math.sin(ang), sh[1] - 29 * Math.cos(ang)];
    const far = [[sh[0] - 8, sh[1] - 27], [10, 52]], sides = (n, f) => (side === 'left' ? [n, f] : [f, n]);
    return place([['SHOULDER', ...both(sh)], ['ELBOW', ...sides(e, far[0])], ['WRIST', ...sides([e[0], e[1] - 25], far[1])], ['HIP', ...both(hip)], ['KNEE', ...sides([-10, 42], [8, 46])], ['ANKLE', ...sides([-34, 8], [8, 5])], ['HEEL', ...sides([-38, 4], [4, 0])], ['FOOT_INDEX', ...sides([-24, 0], [22, 0])], ['EAR', ...both([sh[0] + 16, sh[1] + 9])]], side);
  };
}
/** Split stance. From the front the back foot is hidden. */
function splitFront(side, k, { cave = 0 } = {}) {
  const l = squatFront(k, { depth: 35, cave, only: side }), s = side.toUpperCase(), o = side === 'left' ? 'RIGHT' : 'LEFT';
  for (const j of ['ANKLE', 'HEEL', 'FOOT_INDEX']) { l[LM[`${o}_${j}`]] = { ...l[LM[`${o}_${j}`]], y: l[LM[`${s}_${j}`]].y - 0.05, visibility: 0.1 }; }
  l[LM[`${o}_KNEE`]] = { ...l[LM[`${o}_KNEE`]], visibility: 0.4 };
  return l;
}
function splitSide(side, k) {
  const hip = [-6, mix(82, 52, k)], leg = (ax, ay) => { const d = Math.hypot(ax - hip[0], ay - hip[1]), h = Math.sqrt(Math.max(0, 43 * 43 - (d / 2) ** 2)); return [(hip[0] + ax) / 2 + ((hip[1] - ay) / d) * h, (hip[1] + ay) / 2 + ((ax - hip[0]) / d) * h]; };
  const sides = (n, f) => (side === 'left' ? [n, f] : [f, n]);
  return place([['SHOULDER', ...both([-3, hip[1] + 50])], ['ELBOW', ...both([2, hip[1] + 22])], ['WRIST', ...both([4, hip[1]])], ['HIP', ...both(hip)], ['KNEE', ...sides(leg(30, 6), leg(-50, 17))], ['ANKLE', ...sides([30, 6], [-50, 17])], ['HEEL', ...sides([26, 2], [-54, 14])], ['FOOT_INDEX', ...sides([44, 1], [-41, 2])], ['EAR', ...both([0, hip[1] + 68])]], side);
}
/** On their side facing the phone, propped on that elbow. */
function sidePlankPose(side, sag = 0) {
  const m = side === 'left' ? 1 : -1, at = (x, y) => [x * m, y], sides = (low, high) => (side === 'left' ? [low, high] : [high, low]);
  return place([['SHOULDER', ...sides(at(46, 32), at(38, 62))], ['ELBOW', ...sides(at(48, 5), at(24, 80))], ['WRIST', ...sides(at(70, 3), at(4, 58))], ['HIP', ...sides(at(-2, 24 - sag), at(-4, 42 - sag))], ['KNEE', ...sides(at(-44, 14 - sag / 2), at(-46, 26 - sag / 2))], ['ANKLE', ...sides(at(-86, 5), at(-88, 14))], ['HEEL', ...sides(at(-90, 2), at(-92, 12))], ['FOOT_INDEX', ...sides(at(-92, 6), at(-94, 16))], ['EAR', ...both(at(60, 56))]], null);
}

test('every new rep exercise counts, and corrects what it says it does', () => {
  const cases = [
    [bridge, 'lateral', null, bridgePose, [[{ top: 0.72 }, 'hips-short'], [{ far: 24 }, 'feet-far']]],
    [pushUp, 'lateral', null, pushUpPose, [[{ sag: 14 }, 'hips-low'], [{ sag: -24 }, 'hips-high'], [{ depth: 0.8 }, 'shallow']]],
    ...['left', 'right'].map(side => [row, 'lateral', side, rowPose(side), [[{ rise: 28 }, 'swinging'], [{ pull: 0.58 }, 'short-pull']]]),
    ...['left', 'right'].map(side => [split, 'anterior', side, (k, o) => splitFront(side, k, o), [[{ cave: 8 }, 'knee-in'], [{ cave: -11 }, 'knee-out']]]),
    ...['left', 'right'].map(side => [split, 'lateral', side, k => splitSide(side, k), []]),
    [hinge, 'lateral', null, (k, o) => squatSide(k, { knee: 165, lean: 65, ...o }), [[{ knee: 115 }, 'squatting'], [{ lean: 45 }, 'shallow']]],
  ];
  for (const [ex, view, side, pose, faults] of cases) {
    const name = `${ex.id} ${view} ${side}`, good = train(ex, view, side, pose, Array(ex.dose.reps).fill({}));
    assert.deepEqual([good.reps.length, good.faults, good.side], [ex.dose.reps, {}, side ?? good.side], `${name}: ${good.message}`);
    for (const [change, id] of faults) assert.equal(train(ex, view, side, pose, [{}, change, {}]).faults[id], 1, `${name} ${id}`);
    if (side) assert.equal(train(ex, view, side === 'left' ? 'right' : 'left', pose, [{}, {}]).reps.length, 0, `${name}: the wrong side isn't counted`);
  }
});

test('words are for the side being worked', () => {
  const [first, second] = stepsOf([{ exercise: split, sets: 1 }]);
  assert.deepEqual([first.exercise.tracking.faults[0].name, second.exercise.tracking.faults[0].name], ['Left knee moved inward', 'Right knee moved inward']);
  assert.ok(!JSON.stringify([first, second]).includes('{'+'side'));
  assert.ok(train(split, 'anterior', 'right', (k, o) => splitFront('right', k, o), [{ cave: 8 }]).said.includes('Knee out'));
});

test('resting flat between push-ups is not a rep', () => {
  const coach = createCoach(pushUp, { view: 'lateral', limits });
  for (let t = 0; t < 1600; t += 33) coach.update(pushUpPose(0), t, 3 / 4);
  // Down, then arms stretched out on the floor and back again, as in a hand-release push-up
  for (let t = 1600; t < 9000; t += 33) {
    const l = pushUpPose(Math.min(1, (t - 1600) / 800)), out = t > 4000 && t < 6000;
    for (const s of ['LEFT', 'RIGHT']) if (out) { const at = l[LM[`${s}_SHOULDER`]]; l[LM[`${s}_ELBOW`]] = { ...at, x: at.x + 0.12, y: at.y + 0.005 }; l[LM[`${s}_WRIST`]] = { ...at, x: at.x + 0.23, y: at.y + 0.01 }; }
    coach.update(l, t, 3 / 4);
  }
  assert.equal(coach.finish().reps.length, 0);
});

test('a side plank is held on the side that was asked for', () => {
  for (const side of ['left', 'right']) {
    const run = (sagAt, who = side) => { const c = createCoach(sidePlank, { view: 'anterior', side, limits }); let s; for (let t = 0; t < 29000; t += 33) { s = c.update(sidePlankPose(who, sagAt(t)), t, 3 / 4); if (s.phase === 'done') break; } return { ...c.finish(), message: s.message }; };
    const good = run(() => 0);
    assert.deepEqual([good.held, good.faults, good.side], [20, {}, side], good.message);
    assert.deepEqual(run(t => (t > 6000 && t < 9000 ? 16 : 0)).faults, { 'hips-low': 1 });
    assert.equal(run(() => 0, side === 'left' ? 'right' : 'left').message, `Turn onto your ${side} side`);
  }
});

test('the hands-free workout warms up first and ends with the stretch', () => {
  const items = STARTER.items.map(({ id, ...how }) => ({ exercise: load(id), ...how })), steps = stepsOf(items);
  const order = items.map(i => ['warm-up', 'main', 'cool-down'].indexOf(i.exercise.planning.phase));
  assert.deepEqual(order, [...order].sort());
  assert.equal(items.filter(i => i.exercise.planning.phase === 'warm-up').length, 4);
  assert.deepEqual(steps.slice(1, 5).map(s => s.rest_s), [20, 20, 20, 40]);
  assert.ok(minutesOf(items) >= 20 && minutesOf(items) <= 30, `${minutesOf(items)} minutes`);
  for (const { exercise, views = [] } of items) for (const v of views) assert.ok(exercise.guide.views.includes(v));
});

test('demos face the way people look on screen', () => {
  // Drawn facing right, and each flip turns that round. Facing right means the right side is nearest, until it's mirrored
  const facesRight = (ex, how) => (exerciseScene(ex.guide.demo, how).draw(1).match(/scale\(-1 1\)/g) ?? []).length % 2 === 0;
  for (const ex of [plank, pushUp, bridge, row, hinge, squat, split]) {
    for (const mirror of [false, true]) {
      assert.equal(facesRight(ex, { view: 'lateral', side: 'right', mirror }), !mirror, `${ex.id} right ${mirror}`);
      assert.equal(facesRight(ex, { view: 'lateral', side: 'left', mirror }), mirror, `${ex.id} left ${mirror}`);
    }
  }
  // Facing you and lying on their left, their head is on your right, or on the left in a mirror
  const shoulder = side => sidePlankPose(side)[LM[`${side.toUpperCase()}_SHOULDER`]].x > sidePlankPose(side)[LM[`${side.toUpperCase()}_ANKLE`]].x;
  for (const side of ['left', 'right']) assert.equal(facesRight(sidePlank, { view: 'anterior', side }), shoulder(side));
  assert.equal(facesRight(sidePlank, { view: 'anterior', side: 'left', mirror: true }), false);
});

test('the voice names the side to turn, and demos follow the side they chose', () => {
  const words = items => { const w = createWorkout(items, limits); return w.opening; };
  assert.match(words([{ exercise: row }, { exercise: plank }]), /Turn side-on, with your left side nearest the phone/);
  for (const side of ['left', 'right']) {
    const w = createWorkout([{ exercise: pushUp }], limits);
    const flip = l => (side === 'left' ? l : l.map((_, i) => { const from = l[i < 11 ? i : i % 2 ? i + 1 : i - 1]; return { ...from, x: 3 / 4 - from.x }; }));
    assert.equal(w.side, null);
    for (let t = 0; t < 1600; t += 33) w.tick(flip(pushUpPose(0)), t, 3 / 4);
    assert.equal(w.side, side);
  }
});

test('squats are corrected when knees drift outside the toes, but not for sitting between turned-out feet', () => {
  const faults = change => train(squat, 'anterior', null, squatFront, [{}, change, {}]);
  assert.deepEqual(faults({ cave: -11 }).faults, { 'knees-out': 1 });
  assert.deepEqual(faults({ cave: -11, only: 'left' }).faults, { 'left-knee-out': 1 });
  assert.deepEqual(faults({ cave: -11, only: 'right' }).faults, { 'right-knee-out': 1 });
  assert.ok(faults({ cave: -11 }).said.includes('Knees over toes'));
  assert.deepEqual(faults({ cave: -4 }).faults, {});
});

/** A push-up on the knees, shins off the floor behind them. */
function kneePushUpPose(k, { depth = 1, sag = 0 } = {}) {
  const up = mix(0.05, 1.05, k * depth), sh = [40, mix(58, 20, k * depth)], elbow = [sh[0] - 29 * Math.sin(Math.acos(1 - Math.min(1, up))), sh[1] - 29 * (1 - up)];
  const kn = [-44, 5], hip = [kn[0] + (sh[0] - kn[0]) * 0.46, kn[1] + (sh[1] - kn[1]) * 0.46 - sag * k];
  return place([['SHOULDER', ...both(sh)], ['ELBOW', ...both(elbow)], ['WRIST', ...both([42, 2])], ['HIP', ...both(hip)], ['KNEE', ...both(kn)], ['ANKLE', ...both([-76, 30])], ['HEEL', ...both([-80, 32])], ['FOOT_INDEX', ...both([-84, 20])], ['EAR', ...both([sh[0] + 18, sh[1] + 5])]], 'left');
}
/** Both hands from the shoulders to overhead. */
function pressPose(k, { left = 1, right = 1, top = 1, lean = 0 } = {}) {
  const l = squatFront(0), torso = l[LM.LEFT_HIP].y - l[LM.LEFT_SHOULDER].y;
  for (const [s, share] of [['LEFT', left], ['RIGHT', right]]) {
    const sh = l[LM[`${s}_SHOULDER`]];
    l[LM[`${s}_WRIST`]] = { ...sh, y: sh.y - torso * (0.15 + 0.75 * k * share * top) };
    l[LM[`${s}_ELBOW`]] = { ...sh, y: sh.y + torso * (0.4 - 0.85 * k * share * top) };
  }
  for (const j of ['SHOULDER', 'EAR']) for (const s of ['LEFT', 'RIGHT']) l[LM[`${s}_${j}`]] = { ...l[LM[`${s}_${j}`]], x: l[LM[`${s}_${j}`]].x + lean * k };
  return l;
}
const turned = l => l.map((_, i) => { const from = l[i < 11 ? i : i % 2 ? i + 1 : i - 1]; return { ...from, x: 3 / 4 - from.x }; });

test('the second batch of coached exercises counts, and corrects what it says it does', () => {
  const hingeAt = (k, o) => squatSide(k, { knee: 165, lean: 65, ...o });
  const cases = [
    [kneePushUp, 'lateral', null, kneePushUpPose, [[{ sag: 14 }, 'hips-low'], [{ depth: 0.8 }, 'shallow']]],
    [romanian, 'lateral', null, hingeAt, [[{ knee: 115 }, 'squatting'], [{ lean: 45 }, 'shallow']]],
    [singleLeg, 'lateral', 'left', hingeAt, [[{ knee: 115 }, 'squatting']]],
    [singleLeg, 'lateral', 'right', (k, o) => turned(hingeAt(k, o)), [[{ knee: 115 }, 'squatting']]],
    [goblet, 'anterior', null, squatFront, [[{ cave: 8 }, 'knees-in'], [{ cave: -11 }, 'knees-out']]],
    [goblet, 'lateral', null, squatSide, [[{ lean: 62 }, 'chest-down']]],
    [press, 'anterior', null, pressPose, [[{ left: 0.72 }, 'left-behind'], [{ right: 0.72 }, 'right-behind'], [{ top: 0.72 }, 'short-press']]],
  ];
  for (const [ex, view, side, pose, faults] of cases) {
    const name = `${ex.id} ${view} ${side}`, good = train(ex, view, side, pose, Array(ex.dose.reps).fill({}));
    assert.deepEqual([good.reps.length, good.faults], [ex.dose.reps, {}], `${name}: ${good.message}`);
    for (const [change, id] of faults) assert.equal(train(ex, view, side, pose, [{}, change, {}]).faults[id], 1, `${name} ${id}`);
  }
  assert.equal(train(press, 'anterior', null, pressPose, [{ left: 0.2 }]).reps.length, 0, 'one arm alone is not a press');
});

test('the library covers every movement, level and finding a plan needs', () => {
  const all = index.map(e => load(e.id)), has = f => all.filter(f);
  for (const p of ['mobility', 'squat', 'single-leg', 'hinge', 'push', 'pull', 'accessory', 'core', 'power', 'stretch']) assert.ok(has(e => e.planning.pattern === p).length, p);
  // A beginner has something for each main movement without weights
  for (const p of ['squat', 'hinge', 'push', 'pull', 'core']) assert.ok(has(e => e.planning.pattern === p && e.planning.level === 1 && !e.planning.equipment.flat().includes('dumbbell')).length, `${p} for beginners`);
  for (const f of ['Heel Rise', 'Restricted Dorsiflexion', 'Shoulder Reach Limited', 'Knee Valgus', 'Reduced Squat Depth']) assert.ok(has(e => e.planning.helps.includes(f)).length >= 2, f);
  // Jumping and swinging is never offered to beginners, or with pain in the legs or back
  for (const e of has(x => x.planning.pattern === 'power')) assert.ok(e.planning.level > 1 && ['Foot or ankle', 'Knee', 'Hip', 'Lower back'].every(a => e.planning.avoid_with_pain.includes(a)), e.id);
  // Easier and harder lead somewhere sensible
  for (const e of all) for (const h of e.planning.harder) assert.ok(load(h).planning.level >= e.planning.level, `${e.id} to ${h}`);
});
