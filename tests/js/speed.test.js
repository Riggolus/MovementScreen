import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createSpeedLog, EDGE_CM, errorsOf, liftsIn, powerOf, slowdownOf, speedOf } from '../../static/speed/rep_speed.js';
import { speedTrialOf } from '../../static/speed/speed_view.js';
import { createWorkout } from '../../static/exercises/workout.js';
import { DEFAULT_THRESHOLDS as limits } from '../../static/analysis/thresholds.js';
import { LM } from '../../static/analysis/joint_angles.js';
import { squatSide } from '../helpers/people.js';

const goblet = JSON.parse(fs.readFileSync(new URL('../../static/exercises/library/goblet-squat.json', import.meta.url), 'utf8'));
const LENGTHS = { torso: 50, thigh: 43, shin: 42, shoulders: 36, hips: 24, upperArm: 29, forearm: 25 }; // of the simulated person
/** The same "random" numbers each time. */
const noise = seed => () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 - 0.5; };
const ease = x => (1 - Math.cos(Math.PI * Math.min(1, Math.max(0, x)))) / 2;
const shoulderCm = k => (0.95 - squatSide(k, { lean: 30 })[LM.LEFT_SHOULDER].y) / 0.0045, FULL = shoulderCm(0) - shoulderCm(1);
/** The same definition without jitter, from very many moments: 2 cm off the bottom to 2 cm off the top. */
function truth(up) {
  const heights = Array.from({ length: 5001 }, (_, i) => shoulderCm(1 - ease(i / 5000))), at = cm => (heights.findIndex(h => h >= cm) / 5000) * up;
  return { cm: FULL - 2 * EDGE_CM, s: at(shoulderCm(0) - EDGE_CM) - at(shoulderCm(1) + EDGE_CM) };
}

/** How deep at time t (s): 1.2 s down, a pause, up in `up` seconds, 0.8 s standing. */
function depthAt(t, ups, pause) {
  for (const up of ups) {
    const all = 1.2 + pause + up + 0.8;
    if (t < all) return t < 1.2 + pause ? ease(t / 1.2) : 1 - ease((t - 1.2 - pause) / up);
    t -= all;
  }
  return 0;
}
/** A whole trial through the real workout. jitter is in cm, each way. */
function trial(sets, { fps = 30, jitter = 0.6, pause = 0.2, lost = null, bendAfter = false, advise = false, said = [] } = {}) {
  const exercise = { ...speedTrialOf(goblet), dose: { sets: sets.length, reps: sets[0].length, rest_s: 10 } };
  const workout = createWorkout([{ exercise, views: sets.map(() => 'lateral') }], limits), log = createSpeedLog(LENGTHS, { advise }), random = noise(7);
  let from = null, over = null, restFrom = null;
  for (let t = 0; t < 200000 && (over === null || t < over + 1300); t += (1000 / fps) * (1 + 0.3 * random())) {
    const set = workout.done.length, ups = sets[Math.min(set, sets.length - 1)];
    // Between sets the weight goes on the floor and is picked up again
    const k = from !== null ? depthAt((t - from.t) / 1000, sets[from.set], pause) : 0, resting = restFrom !== null && t - restFrom > 900 && t - restFrom < 5000;
    const pose = squatSide(resting && bendAfter ? 1 : k, resting && bendAfter ? { lean: 85 } : { lean: 30 });
    const l = pose.map(p => ({ ...p, x: p.x + random() * 2 * jitter * 0.0045, y: p.y + random() * 2 * jitter * 0.0045 }));
    const seen = lost && from && (t - from.t) / 1000 > lost[0] && (t - from.t) / 1000 < lost[1] ? null : l;
    const s = workout.tick(seen, t, 1), working = s.mode === 'work' && set === workout.done.length;
    const stop = log.add(seen, t, { set: workout.done.length, working, started: s.started, side: workout.side, counted: workout.counted, target: exercise.dose.reps });
    if (stop) said.push([workout.done.length + 1, workout.counted, stop]);
    if (working && s.started && (from === null || from.set !== workout.done.length)) from = { t: t + 400, set: workout.done.length };
    if (s.mode === 'rest') restFrom ??= t;
    if (s.mode === 'done') over ??= t;
  }
  return log.finish(workout.done.map(d => d.result.reps.length));
}
const close = (a, b, share, what) => assert.ok(Math.abs(a / b - 1) <= share, `${what}: ${a.toFixed(3)}, expected ${b.toFixed(3)}`);

test('distance and speed are close to the truth at different speeds, frame rates and pauses', () => {
  for (const fps of [15, 30, 60]) for (const pause of [0, 0.2, 2]) for (const up of [0.6, 0.9, 1.5]) {
    const [set] = trial([[up, up, up, up]], { fps, pause }), what = `${fps}/s, pause ${pause}, up ${up}`;
    assert.deepEqual([set.problem, set.reps.length, set.reps.every(Boolean)], [null, 4, true], what);
    for (const r of set.reps) { close(r.cm, truth(up).cm, 0.08, `${what} distance`); close(speedOf(r), speedOf(truth(up)), 0.2, `${what} speed`); }
  }
});

test('the last rep counts in full, and slowing down is seen', () => {
  const [a, b] = trial([[0.7, 0.7, 0.75, 0.8, 0.9, 1], [0.8, 0.8, 0.8, 0.8, 0.8, 0.8]], { bendAfter: true });
  assert.deepEqual([a.reps.length, b.reps.length], [6, 6]);
  close(a.reps.at(-1).cm, FULL - 4, 0.08, 'last rep');
  const real = 1 - (0.7 / 0.9 + 0.7 / 1) / 2; // speeds, compared with the fastest
  assert.ok(Math.abs(slowdownOf(a.reps) - real) < 0.07, `${slowdownOf(a.reps)} for ${real}`);
  assert.ok(slowdownOf(b.reps) < 0.1, `${slowdownOf(b.reps)}`);
});

test('a slow patch halfway up is part of the lift', () => {
  const path = [], add = (s, f) => { const t0 = path.length ? path.at(-1).t + 33 : 0; for (let t = 0; t < s * 1000; t += 33) path.push({ t: t0 + t, cm: f(t / 1000 / s) }); };
  add(1, () => 100); add(1, x => 100 - 45 * ease(x)); add(0.6, x => 55 + 20 * ease(x)); add(0.5, () => 75); add(0.6, x => 75 + 25 * ease(x)); add(1, () => 100);
  const [lift, ...more] = liftsIn(path);
  assert.equal(more.length, 0);
  close(lift.cm, 41, 0.05, 'distance'); assert.ok(lift.s > 1.35 && lift.s < 1.7, `time: ${lift.s}`);
});

test('it says so instead of guessing', () => {
  assert.deepEqual(liftsIn([]), []);
  assert.deepEqual(liftsIn(Array.from({ length: 200 }, (_, i) => ({ t: i * 33, cm: 100 + (i % 7) }))), [], 'swaying is not a rep');
  assert.equal(trial([[0.8, 0.8, 0.8, 0.8]], { fps: 9 })[0].problem, 'slow');
  const stutter = trial([[0.8, 0.8, 0.8, 0.8]], { pause: 0.2, lost: [1.6, 1.95] })[0].reps;
  assert.deepEqual(stutter.map(Boolean), [false, true, true, true]);
  assert.equal(slowdownOf(stutter.slice(0, 3)), null);
  assert.equal(createSpeedLog(LENGTHS).finish([3])[0].problem, 'unseen');
});

test('power and errors', () => {
  const rep = { cm: 50, s: 0.8 };
  assert.deepEqual([Math.round(powerOf(rep, 60).weight), powerOf(rep, 60).total, Math.round(powerOf(rep, 60, 80).total)], [368, null, 800]);
  const e = errorsOf([{ reps: [rep, null, { cm: 40, s: 1 }] }], { '0-0': { cm: 40, s: 0.8 }, '0-1': { cm: 1, s: 1 }, '0-2': { cm: 50, s: 1 }, '4-4': { cm: 1, s: 1 } });
  assert.deepEqual([e.reps, +e.distance.typical.toFixed(3), +e.distance.bias.toFixed(3), e.time.typical], [2, 0.225, 0.025, 0]);
  assert.equal(errorsOf([{ reps: [rep] }], { '0-0': { cm: 40, s: 0 } }), null);
});

test('the trial changes only what is said at the start', () => {
  const t = speedTrialOf(goblet);
  assert.deepEqual({ ...t, tracking: { ...t.tracking, start_say: goblet.tracking.start_say } }, goblet);
});

test('says when to stop: once a set, after enough reps, and only when they really slow down', () => {
  const hear = (sets, more) => { const said = [], result = trial(sets, { advise: true, said, ...more }); return { said: said.map(x => x.slice(0, 2)), advised: result.map(s => s.advised ?? null) }; };
  const steady = Array(8).fill(0.8), tired = [0.7, 0.7, 0.75, 0.8, 1, 1.2, 1.4, 1.6];
  for (const fps of [15, 30]) for (const jitter of [0.3, 0.6, 1]) {
    assert.deepEqual(hear([steady, steady], { fps, jitter }), { said: [], advised: [null, null] }, `${fps} ${jitter}`);
    const { said, advised } = hear([tired, tired], { fps, jitter });
    assert.deepEqual(said.map(x => x[0]), [1, 2], 'once in each set');
    assert.ok(said.every(([, rep]) => rep === 5 || rep === 6), JSON.stringify(said));
    assert.deepEqual(advised, said.map(x => x[1]));
  }
  assert.deepEqual(hear([[0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 1.6]]).said, [], 'too late after the last rep');
  assert.deepEqual(hear([[0.7, 0.7, 0.7, 1.1, 0.7, 0.7, 0.7]]).said, [], 'one slow rep is not enough');
  const quiet = []; trial([tired], { said: quiet });
  assert.deepEqual(quiet, [], 'only when asked for');
});
