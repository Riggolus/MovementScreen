import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createPace, isPace, paceFocus, paceOf, paceText } from '../../static/exercises/tempo.js';
import { prescribe } from '../../static/exercises/dose.js';
import { createWorkout } from '../../static/exercises/workout.js';
import { readWorkout, recordOf, workoutsHtml } from '../../static/exercises/history.js';
import { DEFAULT_THRESHOLDS as limits } from '../../static/analysis/thresholds.js';
import { squatFront, squatSide } from '../helpers/people.js';

const squat = JSON.parse(fs.readFileSync(new URL('../../static/exercises/library/squat.json', import.meta.url), 'utf8'));
const SMOOTHLY = x => (1 - Math.cos(x * Math.PI)) / 2, EVENLY = x => x;
/** How deep someone is, from 0 to 1, for a rep of these seconds with a second of standing after it. */
function depthAt(s, [down, pause, up], shape = SMOOTHLY) {
  return s < down ? shape(s / down) : s < down + pause ? 1 : s < down + pause + up ? shape(1 - (s - down - pause) / up) : 0;
}
let seed = 7;
const wobble = size => { seed = (seed * 16807) % 2147483647; return (seed / 2147483647 - 0.5) * 2 * size; };

/** One rep at a time, as measured. */
function timed(asked, took, { fps = 30, shape, noise = 1.5 } = {}) {
  const pace = createPace(asked), out = [];
  for (let rep = 0; rep < 6; rep++) {
    const length = took[0] + took[1] + took[2] + 1;
    for (let s = 0; s < length; s += 1 / fps) pace.add((rep * length + s) * 1000, 8 + 87 * depthAt(s, took, shape) + wobble(noise));
    out.push(pace.rep());
  }
  return out;
}

test('someone keeping the tempo is never told off, however they move', () => {
  for (const asked of [[3, 0, 1, 0], [1, 2, 1, 0], [3, 2, 1, 0]]) for (const shape of [SMOOTHLY, EVENLY]) for (const fps of [10, 15, 30]) for (const noise of [0, 3]) for (const more of [1, 1.4]) {
    const reps = timed(asked, asked.map(s => s * more), { fps, shape, noise });
    assert.ok(reps.every(r => r && !r.fast), `${asked} ${shape.name} ${fps} ${noise} ${more}: ${JSON.stringify(reps[1])}`);
  }
});

test('rushing down, or bouncing out of the bottom, is noticed', () => {
  for (const shape of [SMOOTHLY, EVENLY]) for (const fps of [10, 15, 30]) for (const noise of [0, 3]) {
    const is = (asked, took, what) => { const reps = timed(asked, took, { fps, shape, noise }); assert.ok(reps.every(r => r?.fast === what), `${asked} ${took} ${shape.name} ${fps} ${noise}: ${JSON.stringify(reps)}`); };
    is([3, 0, 1, 0], [1.2, 0, 1], 'down');
    is([3, 2, 1, 0], [1.2, 2, 1], 'down');
    is([3, 2, 1, 0], [3, 0, 1], 'pause');
    is([1, 2, 1, 0], [1.2, 0.2, 1], 'pause');
  }
});

test('the times are about right', () => {
  for (const shape of [SMOOTHLY, EVENLY]) for (const [down, pause] of [[1.5, 0], [3, 2], [4, 1]]) for (const r of timed([3, 2, 1, 0], [down, pause, 1], { shape })) {
    assert.ok(Math.abs(r.down - down) < down * 0.25 + 0.1, `${down}: ${r.down}`);
    assert.ok(Math.abs(r.pause - pause) < 0.5, `${pause}: ${r.pause}`);
  }
});

test('without a clear start there is no answer', () => {
  const pace = createPace([3, 0, 1, 0]);
  assert.equal(pace.rep(), null);
  for (let t = 0; t < 3000; t += 33) pace.add(t, 80 + 10 * Math.sin(t / 300));
  assert.equal(pace.rep(), null);
});

/** A whole set in front of the camera. took: the seconds for each rep */
function set(view, tempo, took, { change = {}, dose = {} } = {}) {
  const exercise = prescribe(squat, { sets: 1, reps: took.length, rest_s: 60, tempo, ...dose }), workout = createWorkout([{ exercise, view }], limits), said = [];
  const lengths = took.map(x => x[0] + x[1] + x[2] + 1), pose = view === 'lateral' ? squatSide : squatFront;
  let from = null;
  for (let t = 0; t < 200000; t += 33) {
    let s = from === null ? 0 : (t - from) / 1000, i = 0;
    while (i < took.length - 1 && s >= lengths[i]) s -= lengths[i++];
    const state = workout.tick(pose(from === null ? 0 : depthAt(s, took[i]), change), t, 1);
    if (state.say) said.push(state.say);
    if (state.mode === 'done') break;
    if (state.started && from === null) from = t + 100;
  }
  return { workout, said, result: workout.done[0].result, report: workout.done[0].report };
}

test('a cue comes after a rushed rep, not twice running, and praise when it is better', () => {
  for (const view of ['anterior', 'lateral']) {
    const fast = [1.2, 0, 1], good = [3, 0, 1], { said, result, report } = set(view, [3, 0, 1, 0], [good, fast, fast, fast, good, good]);
    assert.deepEqual(result.reps.map(r => !!r.pace?.fast), [false, true, true, true, false, false], view);
    assert.deepEqual(said.slice(1), ['one', '2. Slower on the way down.', 'three', '4. Slower on the way down.', 'five. One more. Better.', 'six'], view);
    assert.deepEqual(result.faults, {}, 'tempo is not a form fault');
    assert.match(report.pace, /^About [\d.]+ s down, asked for 3\. Too fast on 3 of 6 reps\.$/);
  }
});

test('form comes before tempo', () => {
  const { said, result } = set('lateral', [3, 0, 1, 0], [[1.2, 0, 1], [1.2, 0, 1]], { change: { lean: 70 } });
  assert.ok(result.faults['chest-down'] > 0 && result.reps[0].pace.fast);
  assert.ok(!said.some(s => /Slower/.test(s)));
});

test('without a tempo nothing is timed', () => {
  const { said, result, report } = set('anterior', undefined, [[1, 0, 1], [1, 0, 1]]);
  assert.ok(!result.pace && !report.pace && result.reps.every(r => !r.pace) && !said.some(s => /Slower|Pause/.test(s)));
});

test('it is saved, shown, and read back safely', () => {
  const { workout } = set('anterior', [3, 2, 1, 0], [[1.2, 2, 1], [1.2, 2, 1], [1.2, 2, 1]]), record = recordOf('Squat', workout.done);
  assert.ok(isPace(record.sets[0].pace));
  assert.deepEqual(readWorkout(JSON.parse(JSON.stringify(record))), record);
  assert.match(workoutsHtml([{ ...record, id: 1 }]), /Set 1 tempo: About .* Too fast on 3 of 3 reps/);
  assert.equal(readWorkout({ ...record, sets: [{ ...record.sets[0], pace: { down: '<b>' } }] }).sets[0].pace, undefined);
  assert.equal(paceFocus(record.sets[0].pace), 'Slower on the way down.');
  assert.equal(paceFocus(paceOf([{ pace: { down: 1, pause: 0, fast: 'down' } }, ...Array(5).fill({ pace: { down: 3, pause: 0 } })])), null, 'one slip is not worth a reminder');
  assert.equal(paceOf([{}, {}]), null);
  assert.match(paceText([3, 0, 1, 0], { down: 3, pause: 0, fast_down: 0, fast_pause: 0, of: 1 }), /Well paced/);
});
