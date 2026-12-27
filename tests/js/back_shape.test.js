import test from 'node:test';
import assert from 'node:assert/strict';
import { backShapeHtml, backText, isShape, roundingShapes, shapeOf } from '../../static/spine/back_shape.js';
import { curveOf } from '../../static/spine/outline.js';
import { measureRounding } from '../../static/spine/baseline.js';
import { backAt, createReplayRecorder } from '../../static/replay/replay_data.js';
import { readBackup, writeBackup } from '../../static/data/backup.js';

/** A back bent by k, optionally tilted and further from the joints. */
const points = (k, tilt = 0, away = 0.2) => Array.from({ length: 33 }, (_, i) => {
  const u = 0.15 + (0.8 * i) / 32;
  return { u, d: away + tilt * u + k * (1 - ((u - 0.55) / 0.4) ** 2) };
});
const frame = (k, t = 0, ...rest) => ({ t, points: points(k, ...rest), curve: curveOf(points(k, ...rest)) });

test('a shape keeps the bend and drops tilt and distance', () => {
  const a = shapeOf('now', [frame(0.1)]), b = shapeOf('now', [frame(0.1, 0, 0.3, 0.5)]);
  assert.ok(Math.abs(Math.max(...a.d) - 0.1) < 0.002 && a.d[0] === 0 && a.d.at(-1) === 0);
  assert.deepEqual(a.d, b.d);
  assert.ok(Math.max(...shapeOf('now', [frame(-0.05)]).d) <= 0, 'a hollow back bulges the other way');
  assert.equal(shapeOf('now', [{ reason: 'arm' }, { curve: { total: 5 } }]), null);
});

test('the drawn squat back matches the rounding percentage', () => {
  const baseline = { flat: frame(0), round: frame(0.1) }, reps = [{ start: 0, end: 900 }, { start: 1000, end: 1900 }];
  const frames = [...Array.from({ length: 10 }, (_, i) => frame(0.05, i * 90)), ...Array.from({ length: 10 }, (_, i) => frame(0.05, 1000 + i * 90))];
  const rounding = measureRounding(frames, reps, baseline), shapes = roundingShapes(frames, reps, baseline, rounding);
  assert.deepEqual(shapes.map(s => s.key), ['flat', 'round', 'now']);
  const now = shapes.at(-1);
  assert.ok(Math.abs(Math.max(...now.d) - 0.05) < 0.002);
  assert.equal(backText(now.total, shapes), `${Math.round(rounding.total / 5) * 5}% rounded`);
  assert.match(backShapeHtml(shapes), /This test: \d+% rounded/);
  assert.deepEqual(roundingShapes(frames, reps, baseline, { problem: 'x' }), []);
});

test('without a baseline the bend is given in degrees', () => {
  assert.deepEqual([backText(30), backText(-12), backText(3)], ['30° rounded', '12° hollow', 'nearly straight']);
  assert.equal(backShapeHtml([]), '');
  assert.equal(backShapeHtml(undefined), '');
});

const recorded = () => {
  const r = createReplayRecorder(), joints = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, visibility: 1 }));
  r.startSegment({ aspect: 0.5, mirrored: false });
  for (let t = 0; t <= 600; t += 100) {
    r.add(t, joints);
    if (t < 300) r.addBack(t, { line: points(0).map(p => ({ x: p.u, y: 0.4 })), curve: { total: 20 } });
    else r.addBack(t, { reason: 'arm' });
  }
  return r.finish();
};

test('the replay finds the back line, and leaves it out where it was hidden', () => {
  const [s] = recorded().segments, back = backAt(s, 150);
  assert.ok(Math.abs(back.total - 20) < 0.1 && Math.abs(back.line[0].x - 0.15) < 0.001 && Math.abs(back.line[8].x - 0.95) < 0.001);
  assert.equal(backAt(s, 500), null);
  assert.equal(backAt({}, 0), null);
});

test('backups keep the back line and shapes, and survive damage to them', () => {
  const shape = shapeOf('rounded', [frame(0.1)]);
  const record = { screen_type: 'catcow', worst_severity: 'none', recorded_at: '2026-12-27T10:00:00Z', findings: [], stats: [],
    views: [{ label: 'Lateral', angle: 'lateral', metrics: {}, reps: [], back_shapes: [shape, { key: 'rounded', total: 1, d: ['x'] }, { key: '"><b>', total: 1, d: shape.d }] }] };
  const text = writeBackup([{ record, replay: recorded() }], {}).join(''), { entries: [e] } = readBackup(text);
  assert.deepEqual(e.record.views[0].back_shapes, [shape]);
  assert.deepEqual(e.replay.segments[0], recorded().segments[0]);
  const broken = JSON.parse(text);
  broken.assessments[0].replay.segments[0].backXY = 'AAAA';
  const { replay } = readBackup(JSON.stringify(broken)).entries[0];
  assert.equal(replay.segments[0].t.length, 7);
  assert.equal(replay.segments[0].backT, undefined);
  assert.ok(isShape(shape) && !isShape({}) && !isShape(null));
});
