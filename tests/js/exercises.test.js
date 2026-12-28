import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { problemsIn } from '../../static/exercises/schema.js';
import { createCoach, roundsOf } from '../../static/exercises/coach.js';
import { DEFAULT_THRESHOLDS as limits } from '../../static/analysis/thresholds.js';
import { LM } from '../../static/analysis/joint_angles.js';
import { createWorkout, stepsOf, reportOf, STARTER } from '../../static/exercises/workout.js';
import { recordOf, readWorkout, totalsOf, comparison, workoutsHtml } from '../../static/exercises/history.js';
import { backLine } from '../../static/exercises/back_log.js';
import { poseScene } from '../../static/demos/scenes.js';

const DIR = new URL('../../static/exercises/library/', import.meta.url);
const load = id => JSON.parse(fs.readFileSync(new URL(`${id}.json`, DIR), 'utf8'));
const { exercises: index } = load('index');
const [squat, plank, stretch] = ['squat', 'plank', 'hip-flexor-stretch'].map(load);
/** No exercise in the library is timer-only at the moment, but the format allows it. */
const timerOnly = structuredClone(stretch);
delete timerOnly.tracking;
Object.assign(timerOnly, { coaching: 'guided', prompts: [{ at_s: 0, say: 'Kneel on your {side} knee, {other_side} foot in front.' }, ...stretch.prompts] });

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
    [squat, e => { e.tracking.faults[0].now = 'far too many words to say during a rep'; }], [squat, e => { e.tracking.faults.at(-1).now = 'Lower'; }], [squat, e => { e.tracking.faults = null; }], [squat, e => { e.tracking.faults = [null]; }], [squat, e => { e.tracking = 'x'; }],
    [squat, e => { e.tracking.faults[1].unless = 'shift-left'; }], [squat, e => { e.dose.each_side = true; }], [squat, e => { e.tracking.faults[0].over = '--knee_valgus_mild'; }], [plank, e => { e.tracking.position = []; }], [plank, e => { e.tracking.faults[0].during = 'bottom'; }],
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
  const [a, b] = stretch.guide.demo.poses, length = (p, l, i) => Math.hypot(p[l][i][0] - p[l][i + 1][0], p[l][i][1] - p[l][i + 1][1]);
  for (const l of ['trunk', 'nearArm', 'nearLeg', 'farLeg']) for (let i = 0; i + 1 < a[l].length; i++) assert.ok(Math.abs(length(a, l, i) - length(b, l, i)) < 3, `${l} ${i}`);
  const scene = poseScene(stretch.guide.demo);
  assert.notEqual(scene.draw(0), scene.draw(scene.still));
  assert.ok(!/NaN|undefined/.test(scene.draw(1)));
});

test('a whole workout runs without touching the phone', () => {
  const files = { squat, plank, 'hip-flexor-stretch': stretch }, items = STARTER.items.map(({ id, ...views }) => ({ exercise: files[id], ...views }));
  assert.equal(stepsOf(items).length, 3 + 3 + 4);
  const workout = createWorkout(items, limits), said = [], rests = [];
  let s, t = 0, began = null, key = null;
  for (; t < 900000; t += 50) {
    const { exercise, side, view } = workout.step;
    if (key !== s?.rest && s?.mode === 'rest') { rests.push(s.rest); key = s.rest; }
    began = s?.mode === 'work' && s.look === 'good' && /of 8/.test(s.message) ? began ?? t : null;
    const k = began === null ? 0 : (1 - Math.cos((((t - began) % 2600) / 2600) * 2 * Math.PI)) / 2;
    const pose = exercise === squat && view === 'lateral' ? squatSide(k) : exercise === squat ? squatFront(k, workout.done.length ? {} : { cave: 8, only: 'left' }) : exercise === plank ? plankPose() : kneelPose(side);
    s = workout.tick(pose, t, Infinity, workout.wantsBack ? back(exercise === squat ? 25 * k : 0) : null);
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
  assert.ok(said.some(x => /^Turn side-on to the phone\. Lie roughly side-on/.test(x)), 'explains the next exercise');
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
