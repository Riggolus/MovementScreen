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

/** A set of 30 s from 0. It stays at 90, climbs to 126 by 48 s, then falls 1 each second. */
const late = t => (t < 30 ? 90 : t <= 48 ? 90 + (t - 30) * 2 : 126 - (t - 48));

test('the peak is found after the set, and the fall is counted from there', () => {
  const h = heartOf(each(0, 120, late), 0, 30000);
  assert.equal(h.read, 100); assert.ok(h.peak >= 124 && h.peak <= 126); assert.ok(h.late >= 17 && h.late <= 20); assert.ok(h.drop >= 27 && h.drop <= 30);
  assert.match(heartText(h), /peak 12\d, \d+ seconds after the set\. It fell \d+ in the next 30 seconds/);
});

test('a high heart rate left from before the set is not its peak', () => {
  const h = heartOf(each(0, 120, t => (t < 10 ? 140 - t * 4 : late(t))), 0, 30000);
  assert.ok(h.peak < 127);
});

test('there is no fall when the next set starts too soon', () => {
  assert.equal(heartOf(each(0, 120, late), 0, 30000, 70000).drop, undefined);
  assert.ok(heartOf(each(0, 120, late), 0, 30000, 80000).drop > 20);
});

test('one wild reading barely moves the peak', () => {
  const readings = each(0, 120, late); readings[40][1] = 200;
  assert.ok(heartOf(readings, 0, 30000).peak < 145);
});

test('weak and missing readings lower the share, and never count as beats', () => {
  const h = heartOf([...each(0, 20, 130), ...each(20000, 80, 200, 0)], 0, 30000);
  assert.ok(h.read > 60 && h.read < 80); assert.ok(!(h.peak > 130));
  assert.match(heartText(heartOf(each(0, 40, 0, 0), 0, 40000)), /no clear reading/);
  assert.match(heartText({ read: 60, peak: 120, late: 0 }), /during the set\. Clear for only 60%/);
  assert.equal(heartOf(each(900000, 10, 100), 0, 40000), null);
});

test('it is saved with the workout, and comes back from a backup', () => {
  const set = n => ({ exercise: 'squat', name: 'Squat', set: n, side: null, unit: 'reps', target: 8, done: 8, faults: [] });
  const record = { recorded_at: '2026-12-31T10:00:00.000Z', name: 'Test', sets: [set(1), set(2)] };
  const times = [{ start: 5000, end: 45000 }, { start: 105000, end: 145000 }];
  assert.equal(withHeart(record, times, []), record);
  const saved = withHeart(record, times, each(0, 230, 120));
  assert.deepEqual(saved.sets[1].heart, { start: 100, end: 140 });
  assert.deepEqual(readWorkout(JSON.parse(JSON.stringify(saved))), saved);
  assert.match(workoutsHtml([{ ...saved, id: 1 }]), /Set 2\. Heart rate: peak 120/);
  assert.doesNotMatch(workoutsHtml([{ ...record, id: 1 }]), /Heart rate/);
});
