import test from 'node:test';
import assert from 'node:assert/strict';
import { BACK_TESTS, createSwings, postureOf, toRecord } from '../../static/spine/back_tests.js';
import { rateBackTest } from '../../static/spine/back_ratings.js';
import { compareRecordings, groupByTest, measurementsOf } from '../../static/analysis/progress.js';
import { computeGlobalSummary } from '../../static/analysis/movement_summary.js';
import { statusText } from '../../static/analysis/ratings.js';
import { readBackup, writeBackup, writeCsv } from '../../static/data/backup.js';
import { LM } from '../../static/analysis/joint_angles.js';
import { DEFAULT_THRESHOLDS as D } from '../../static/analysis/thresholds.js';

/** Landmarks from near-side points in picture heights, for a 16:9 picture. */
const ASPECT = 16 / 9;
function body(points, near = 'RIGHT') {
  const lms = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.9 }));
  for (const [name, [x, y]] of Object.entries(points)) for (const s of ['LEFT', 'RIGHT']) {
    lms[LM[`${s}_${name}`]] = { x: x / ASPECT, y, z: s === near ? -0.2 : 0.2, visibility: 0.9 };
  }
  return lms;
}
const rad = d => (d * Math.PI) / 180;
const standing = lean => {
  const s = [0.8 + 0.25 * Math.sin(rad(lean)), 0.5 - 0.25 * Math.cos(rad(lean))];
  return body({ HIP: [0.8, 0.5], SHOULDER: s, KNEE: [0.82, 0.7], ANKLE: [0.8, 0.9], ELBOW: [s[0], s[1] + 0.14], WRIST: [s[0], s[1] + 0.27] });
};
const plank = (drop = 0, near) => body({ SHOULDER: [1.2, 0.65], ELBOW: [1.2, 0.8], WRIST: [1.33, 0.81], HIP: [0.95, 0.688 + drop], KNEE: [0.75, 0.718 + drop / 2], ANKLE: [0.55, 0.749] }, near);
const lying = () => body({ SHOULDER: [1.2, 0.78], ELBOW: [1.25, 0.8], WRIST: [1.33, 0.81], HIP: [0.95, 0.785], KNEE: [0.75, 0.79], ANKLE: [0.55, 0.795] });
const allFours = () => body({ SHOULDER: [1.0, 0.55], ELBOW: [1.0, 0.68], WRIST: [1.0, 0.81], HIP: [0.75, 0.57], KNEE: [0.74, 0.79], ANKLE: [0.55, 0.8] });
const curve = total => ({ curve: { total, lower: total * 0.4, upper: total * 0.6 } });

/** Feed a session until it finishes or the time runs out. */
function play(session, ms, at, step = 66) {
  const said = [];
  let last, now = 1000;
  for (let t = 0; t < ms && !last?.done; t += step) {
    const { frame, lms } = at(t, session.startedAt === null ? null : now - session.startedAt);
    last = session.update(frame, now, lms, ASPECT);
    if (last.say) said.push(last.say);
    now += step;
  }
  return { last, said, result: session.finish() };
}

test('joint angles read correctly from the side', () => {
  const p = postureOf(plank(), ASPECT);
  assert.ok(Math.abs(p.sag) < 1 && p.knee > 178 && p.lean > 75);
  assert.ok(postureOf(plank(0.05), ASPECT).sag > 10, 'dropped hips are low');
  assert.ok(postureOf(plank(-0.05), ASPECT).sag < -10, 'raised hips are high');
  assert.equal(postureOf(plank(0, 'LEFT'), ASPECT).side, 'left');
  const hidden = plank();
  hidden[LM.RIGHT_ANKLE].visibility = 0.1;
  assert.equal(postureOf(hidden, ASPECT), null);
});

const swing = (t, every = 3000) => (1 - Math.cos((2 * Math.PI * t) / every)) / 2;

test('hinge counts reps, measures the bend and compares with the baseline', () => {
  const baseline = { flat: { curve: { total: 0, lower: 0, upper: 0 } }, round: { curve: { total: 40, lower: 16, upper: 24 } } };
  const { last, said, result } = play(BACK_TESTS.hinge.create({ target: 3, baseline }), 30000,
    (t, t1) => ({ frame: curve(10), lms: standing(t1 === null ? 2 : 2 + 73 * swing(t1)) }));
  assert.ok(last.done);
  assert.deepEqual(said, ['one', 'two. One more.', 'three']);
  assert.equal(result.reps.length, 3);
  assert.ok(Math.abs(result.metrics.hingeLean - 75) < 2, result.metrics.hingeLean);
  assert.deepEqual(result.spine.reps, [25, 25, 25]);
  assert.match(play(BACK_TESTS.hinge.create({ target: 3 }), 5000, () => ({ frame: curve(0), lms: standing(2) })).result.problem, /No hinges/);
});

test('plank times the hold, sees the hips drop, and ends when they come down', () => {
  const { last, said, result } = play(BACK_TESTS.plank.create(), 60000, t => ({
    frame: curve(-5), lms: t < 2000 ? lying() : t < 34000 ? plank(t > 24000 ? 0.05 : 0) : lying() }));
  assert.ok(last.done);
  assert.deepEqual(said, ['15 seconds', '30 seconds']);
  assert.ok(Math.abs(result.metrics.plankHold - 32) < 0.5, result.metrics.plankHold);
  assert.ok(result.metrics.plankSagChange > 10);
  assert.equal(result.metrics.plankBackChange, 0);
});

test('losing sight for a moment does not end a plank, and a short try starts over', () => {
  const { result } = play(BACK_TESTS.plank.create(), 40000, t => ({
    frame: curve(0), lms: t > 8000 && t < 10000 ? null : t < 20000 ? plank() : lying() }));
  assert.ok(Math.abs(result.metrics.plankHold - 20) < 0.5, result.metrics.plankHold);
  const again = play(BACK_TESTS.plank.create(), 40000, t => ({ frame: curve(0), lms: t < 2000 || (t > 6000 && t < 14000) ? plank() : lying() }));
  assert.ok(Math.abs(again.result.metrics.plankHold - 8) < 0.5, again.result.metrics.plankHold);
});

test('waiting for the first picture is not counted as holding', () => {
  const session = BACK_TESTS.plank.create();
  session.update(curve(0), 0, plank(), ASPECT);
  let now = 17000;
  for (; now < 27000; now += 66) session.update(curve(0), now, plank(), ASPECT);
  assert.ok(Math.abs(session.finish().metrics.plankHold - 10) < 0.3);
});

test('cat-cow counts reps whichever way they start', () => {
  for (const first of [1, -1]) {
    const { last, said, result } = play(BACK_TESTS.catcow.create({ target: 3 }), 40000, (t, t1) => ({
      frame: curve(5 + (t1 === null ? 0 : first * 25 * Math.sin((2 * Math.PI * t1) / 5000)) + (t % 3) - 1), lms: allFours() }));
    assert.ok(last.done);
    assert.equal(said.length, 3);
    assert.equal(result.reps.length, 3);
    assert.ok(Math.abs(result.metrics.catcowRange - 50) < 4, result.metrics.catcowRange);
    assert.ok(Math.abs(result.metrics.catcowLower - 20) < 3);
    for (const i of [1, 2, 3]) assert.ok(Math.abs(result.metrics[`catcowRep${i}`] - 50) < 4);
    for (const r of result.reps) assert.ok(r.start < r.bottom && r.bottom < r.end);
  }
});

test('cat-cow counts every rep once, however untidy the movement', () => {
  let seed = 7;
  const noise = size => { seed = (seed * 16807) % 2147483647; return (seed / 2147483647 - 0.5) * 2 * size; };
  const ease = k => (1 - Math.cos(Math.PI * Math.min(1, Math.max(0, k)))) / 2;
  const styles = { steady: {}, jittery: { jitter: 6 }, 'wobbling at each end': { wobble: 15 }, quick: { move: 900, hold: 100 }, slow: { move: 2500, hold: 1500 }, 'small range': { up: 15, down: -5 }, 'partly unseen': { hide: true } };
  for (const [name, style] of Object.entries(styles)) for (const first of ['up', 'down']) {
    const s = { up: 40, down: -20, move: 1800, hold: 700, jitter: 2, wobble: 0, ...style }, second = first === 'up' ? 'down' : 'up';
    const { result, said } = play(BACK_TESTS.catcow.create({ target: 0 }), 5 * 2 * (s.move + s.hold) + 3500, (t, t1) => {
      const lms = allFours();
      if (t1 === null) return { frame: curve(5), lms };
      const n = Math.min(9, Math.floor(t1 / (s.move + s.hold))), k = (t1 - n * (s.move + s.hold)) / s.move;
      const from = n === 0 ? 5 : s[n % 2 ? first : second], to = s[n % 2 ? second : first];
      if (s.hide && k > 0.9 && to > 0 && noise(1) > -0.4) return { frame: { reason: 'outline' }, lms };
      const v = from + (to - from) * ease(k) + noise(s.jitter) - (k > 1 ? Math.sign(to) * s.wobble * Math.max(0, Math.sin(t1 / 110)) : 0);
      return { frame: curve(v), lms };
    });
    assert.equal(result.reps.length, 5, `${name}, ${first} first`);
    assert.equal(said.length, 5, `${name}, ${first} first`);
    for (const r of result.reps) assert.ok(r.start < r.bottom && r.bottom <= r.end);
  }
});

test('a back that hardly moves is measured without inventing reps', () => {
  const { result } = play(BACK_TESTS.catcow.create({ target: 3 }), 20000, (t, t1) => ({ frame: curve(3 * Math.sin((t1 ?? 0) / 800)), lms: allFours() }));
  assert.equal(result.reps.length, 0);
  assert.ok(result.metrics.catcowRange < 8);
  const swings = createSwings();
  for (let t = 0; t < 5000; t += 60) swings.update(t, (t % 5) - 2);
  assert.equal(swings.ends.length, 0);
  let i = 0;
  const unseen = play(BACK_TESTS.catcow.create(), 9000, (t, t1) => ({ frame: t1 === null ? curve(0) : { reason: 'arm' }, lms: allFours() }));
  assert.match(unseen.result.problem, /arm/);
});

const record = (hold, at) => toRecord('plank', { nearSide: 'left', frameCount: 90, reps: [], metrics: { plankHold: hold, plankSag: 3 } }, { recorded_at: at });
const older = record(30, '2026-01-01T10:00:00.000Z'), newer = record(45, '2026-01-08T10:00:00.000Z');

test('ratings are tracked against the limit each recording was held to', () => {
  assert.equal(statusText(newer), '1 mild');
  const { verdict, rows } = compareRecordings(newer, older, D);
  assert.equal(verdict, 'better');
  assert.deepEqual(rows.map(r => [r.now, r.limit, r.change]), [['45s', '48s', 'better'], ['3°', '14°', 'same']]);
  assert.deepEqual([...measurementsOf(newer, D).values()].map(m => m.over), [true, false]);
  const summary = computeGlobalSummary([newer]);
  assert.equal(summary.ratedCount, 1);
  assert.equal(summary.chains.find(c => c.id === 'trunk_control').rating, 'mild');
  const old = { ...newer, worst_severity: 'measured', findings: [], limits: undefined }; // from before ratings
  assert.equal(statusText(old), 'Measured');
  assert.ok(computeGlobalSummary([old]).chains.every(c => c.rating === 'not_tested'));
  assert.equal(compareRecordings(newer, old, D).rows[0].change, 'same');
});

test('a normal difference between two cat-cow sets is not called progress', () => {
  const set = range => toRecord('catcow', { nearSide: 'left', frameCount: 90, reps: [], metrics: { catcowRange: range } }, { recorded_at: '2026-01-01T10:00:00.000Z' });
  assert.equal(compareRecordings(set(75), set(56), D).verdict, 'same');
  assert.equal(compareRecordings(set(80), set(56), D).verdict, 'better');
});

test('back tests are compared whichever way the person faced', () => {
  const set = (screen, nearSide) => toRecord(screen, { nearSide, frameCount: 90, reps: [], metrics: {} }, { recorded_at: '2026-01-01T10:00:00.000Z' });
  assert.equal(groupByTest([set('catcow', 'left'), set('catcow', 'right')]).length, 1);
  assert.equal(groupByTest([set('catcow', 'left')])[0].label, 'Cat-cow');
  assert.equal(groupByTest(['left', 'right'].map(s => ({ ...set('catcow', s), screen_type: 'squat' }))).length, 2);
});

test('back tests survive a backup and reach the spreadsheet', () => {
  const [{ record: back }] = readBackup(writeBackup([{ record: newer, replay: null }], {}).join('')).entries;
  assert.deepEqual(back.views[0].metrics, newer.views[0].metrics);
  assert.equal(back.worst_severity, 'mild');
  assert.deepEqual(back.limits, newer.limits);
  assert.equal(back.findings[0].name, 'Short Plank Hold');
  assert.match(writeCsv([newer], D), /Time held \(seconds\),Hips away from straight \(degrees\)\r\n.*Mild.*,45,3\r\n$/);
});

const rate = (screen, metrics, profile, extra = {}) => {
  const r = rateBackTest(screen, { metrics, reps: [], ...extra }, profile);
  return [r.worst_severity, ...r.findings.map(x => x.name)];
};
const reps = n => Array.from({ length: n }, (_, i) => ({ start: i, end: i + 1, bottom: i, findings: [] }));
const spine = (total, each = [total, total]) => ({ reps: reps(each.length), spine: { total, lower: null, upper: null, reps: each } });

test('plank time is rated by sex, and hips by how far they leave the line', () => {
  const hold = (s, sex) => rate('plank', { plankHold: s, plankSag: 0 }, { sex })[0];
  assert.deepEqual([hold(80, 'male'), hold(78, 'male'), hold(61, 'male')], ['none', 'mild', 'moderate']);
  assert.deepEqual([hold(48, 'female'), hold(47, 'female'), hold(34, 'female')], ['none', 'mild', 'moderate']);
  assert.equal(hold(50), 'none', 'the lower limits apply when sex is unknown');
  const hips = (sag, change) => rate('plank', { plankHold: 200, plankSag: sag, ...(change !== undefined && { plankSagChange: change }) });
  assert.deepEqual([13, 14, 20, 26].map(v => hips(v)[0]), ['none', 'mild', 'moderate', 'severe']);
  assert.deepEqual(hips(-15), ['mild', 'Hips High in Plank']);
  assert.deepEqual(hips(2, 21), ['moderate', 'Hips Low in Plank'], 'dropping during the hold counts');
});

test('a hinge is only called normal when back rounding was measured', () => {
  assert.deepEqual(rate('hinge', { hingeLean: 70 }), ['measured']);
  assert.deepEqual(rate('hinge', { hingeLean: 70 }, {}, { spine: { problem: 'an arm was in the way' } }), ['measured']);
  assert.deepEqual(rate('hinge', { hingeLean: 45 }), ['mild', 'Shallow Hip Hinge']);
  assert.deepEqual([5, 36, 40, 60, 100].map(v => rate('hinge', { hingeLean: 70 }, {}, spine(v))[0]), ['none', 'none', 'mild', 'moderate', 'severe']);
  const { findings: [found], reps: shown } = rateBackTest('hinge', { metrics: { hingeLean: 70 }, ...spine(62, [70, 30, 62]) });
  assert.deepEqual([found.reps_flagged, found.reps_total], [2, 3]);
  assert.deepEqual(shown.map(r => r.findings.length), [1, 0, 1], 'the replay marks the reps it was seen on');
});

test('cat-cow is rated gently, by age, and never severe', () => {
  const range = (v, ageRange) => rate('catcow', { catcowRange: v }, { ageRange })[0];
  assert.deepEqual([56, 51, 39, 5].map(v => range(v)), ['none', 'mild', 'moderate', 'moderate']);
  assert.deepEqual([range(46, '40–49'), range(42, '60+'), range(39, '60+')], ['none', 'none', 'mild']);
  assert.equal(rateBackTest('catcow', { metrics: { catcowRange: 48 }, reps: [] }).findings[0].confidence.level, 'low');
});

test('nobody is asked to hold a plank until they drop', () => {
  const { said } = play(BACK_TESTS.plank.create({ typical: 20 }), 40000, t => ({ frame: curve(0), lms: t < 34000 ? plank() : lying() }));
  assert.equal(said.filter(s => /typical hold/.test(s)).length, 1);
});
