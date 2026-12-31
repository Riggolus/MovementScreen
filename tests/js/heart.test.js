import test from 'node:test';
import assert from 'node:assert/strict';
import { createHeart, heartOf, heartText, withHeart } from '../../static/watch/heart.js';
import { readWorkout, workoutsHtml } from '../../static/exercises/history.js';

function fakeWatch() {
  let send; const time = { now: 1000000 };
  const heart = createHeart({ addListener: (_, f) => { send = f; } }, () => time.now);
  return { heart, time, send: m => send(m) };
}
/** One reading a second, `bpm` for each. */
const each = (from, seconds, bpm, accuracy = 3) => Array.from({ length: seconds }, (_, i) => [from + i * 1000, typeof bpm === 'function' ? bpm(i) : bpm, accuracy]);

test('a watch with a different clock is matched to the phone', () => {
  const { heart, time, send } = fakeWatch();
  send({ now: time.now - 90000 - 40, s: [[time.now - 90000 - 40, 101, 3]] }); // 90 s behind, and 40 ms on the way
  time.now += 1000;
  send({ now: time.now - 90000 - 500, s: [[time.now - 90000 - 500, 104, 3]] }); // slower on the way
  assert.equal(heart.now, 104);
  assert.deepEqual(heart.since(0).map(r => r[0]), [1000000, 1000540]);
});

test('readings sent twice count once, and broken messages are ignored', () => {
  const { heart, time, send } = fakeWatch();
  send({ now: time.now, s: [[time.now - 1000, 90, 3], [time.now, 91, 3]] });
  send({ now: time.now, s: [[time.now, 91, 3], ['x', 1, 2], null, [time.now, 91]] });
  send({}); send({ now: time.now, s: 'no' });
  assert.equal(heart.since(0).length, 2);
});

test('an old or weak reading is not shown as the heart rate now', () => {
  const { heart, time, send } = fakeWatch();
  send({ now: time.now, s: [[time.now, 120, 0]] });
  assert.equal(heart.now, null); assert.ok(heart.connected);
  send({ now: time.now, s: [[time.now + 1, 120, 2]] });
  assert.equal(heart.now, 120);
  time.now += 6000;
  assert.equal(heart.now, null); assert.ok(!heart.connected);
});

test('a set has its average, its peak just after, and the fall in a minute of rest', () => {
  const readings = [...each(0, 40, i => 100 + i), ...each(40000, 10, 145), ...each(50000, 80, i => 144 - i)];
  const h = heartOf(readings, 0, 40000);
  assert.deepEqual(h, { read: 100, average: 120, peak: 145, drop: 145 - 94, after: 60 });
  assert.match(heartText(h), /average 120, peak 145\. It fell 51 in 60 seconds/);
});

test('a short rest says how long it was, and a very short one has no fall', () => {
  const readings = each(0, 120, i => (i < 40 ? 140 : 140 - (i - 40)));
  assert.equal(heartOf(readings, 0, 40000, 80000).after, 40);
  assert.equal(heartOf(readings, 0, 40000, 60000).drop, undefined);
});

test('weak and missing readings lower the share, and never count as beats', () => {
  const readings = [...each(0, 20, 130), ...each(20000, 20, 200, 0)];
  const h = heartOf(readings, 0, 40000);
  assert.ok(h.read > 45 && h.read < 60); assert.equal(h.peak, 130);
  assert.match(heartText(h), /only \d+% of the set/);
  assert.match(heartText(heartOf(each(0, 40, 0, 0), 0, 40000)), /no clear reading/);
  assert.equal(heartOf(each(900000, 10, 100), 0, 40000), null);
});

test('it is saved with the workout, and comes back from a backup', () => {
  const set = n => ({ exercise: 'squat', name: 'Squat', set: n, side: null, unit: 'reps', target: 8, done: 8, faults: [] });
  const record = { recorded_at: '2026-12-31T10:00:00.000Z', name: 'Test', sets: [set(1), set(2)] };
  const times = [{ start: 5000, end: 45000 }, { start: 105000, end: 145000 }];
  assert.equal(withHeart(record, times, []), record);
  const saved = withHeart(record, times, each(0, 210, 120));
  assert.equal(saved.sets[1].heart.start, 100); assert.equal(saved.sets[1].heart.after, 60);
  assert.deepEqual(readWorkout(JSON.parse(JSON.stringify(saved))), saved);
  assert.match(workoutsHtml([{ ...saved, id: 1 }]), /Set 2\. Heart rate: average 120/);
  assert.doesNotMatch(workoutsHtml([{ ...record, id: 1 }]), /Heart rate/);
});
