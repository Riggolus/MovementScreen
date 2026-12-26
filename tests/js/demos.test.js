import test from 'node:test';
import assert from 'node:assert/strict';
import * as S from '../../static/demos/scenes.js';

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const near = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg}: ${a} vs ${b}`);
const steps = Array.from({ length: 41 }, (_, i) => i / 40);

test('limbs never stretch in side view', () => {
  const poses = steps.flatMap(k => [S.squatSide(k), S.lungeSide(k, true), S.overheadSide(k), S.gaitSide(k, 0)]);
  for (const p of poses) {
    for (const leg of [p.nearLeg, p.farLeg]) {
      near(dist(leg[0], leg[1]), 43, 0.6, 'thigh');
      near(dist(leg[1], leg[2]), 42, 0.6, 'shin');
    }
    near(dist(...p.trunk), 50, 0.01, 'torso');
    near(dist(p.nearArm[0], p.nearArm[1]), 29, 0.01, 'upper arm');
  }
});

test('feet stay planted and knees stay above the floor', () => {
  for (const pose of [S.squatSide, k => S.lungeSide(k, true), S.squatFront, k => S.lungeFront(k, 1)]) {
    const start = pose(0);
    for (const k of steps) {
      const p = pose(k);
      for (const leg of ['nearLeg', 'farLeg']) {
        if (!p[leg].length) continue;
        assert.deepEqual(p[leg].at(-1), start[leg].at(-1));
        for (const joint of p[leg]) assert.ok(joint[1] <= 0.5, 'above the floor');
      }
    }
  }
});

test('a walking foot does not slide while it is on the ground', () => {
  const foot = phase => S.gaitSide(phase, S.GAIT.travel * phase).nearLeg[2][0];
  for (const p of [0.1, 0.2, 0.3, 0.4, 0.5]) near(foot(p), foot(0), 0.01, 'foot');
});

test('every demo loops smoothly and draws valid shapes', () => {
  const scenes = Object.values(S.TUTORIAL_SCENES);
  for (const screen of ['squat', 'lunge', 'overhead', 'gait']) {
    for (const view of ['anterior', 'lateral', '3d']) {
      for (const side of ['left', 'right']) {
        const s = S.movementScene(screen, { view, nearSide: side, leadSide: 'left' });
        scenes.push(s);
        if (view !== '3d' && screen !== 'gait') assert.equal(s.draw(0), s.draw(s.duration - 1e-9));
      }
    }
  }
  scenes.push(...['hinge', 'plank', 'catcow'].map(k => S.movementScene(k)));
  for (const s of scenes) {
    for (const k of [0, 0.25, 0.5, 0.75, 0.999]) {
      assert.doesNotMatch(s.draw(k * s.duration), /NaN|undefined|null/);
      assert.ok(s.label(k * s.duration));
    }
    assert.ok(s.still < s.duration);
  }
});

test('the demo follows the chosen side', () => {
  const left  = S.movementScene('squat', { view: 'lateral', nearSide: 'left' });
  const right = S.movementScene('squat', { view: 'lateral', nearSide: 'right' });
  assert.match(left.draw(1), /scale\(-1 1\)/);
  assert.doesNotMatch(right.draw(1), /scale\(-1 1\)/);
  assert.match(S.movementScene('lunge', { view: 'anterior', leadSide: 'right' }).label(0), /right foot forward/);
});
