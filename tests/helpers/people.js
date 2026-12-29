/** Simulated people for tests. Units are cm, y up, then scaled into the picture. */
import { LM } from '../../static/analysis/joint_angles.js';

export const rad = d => (d * Math.PI) / 180;
export function place(points, side) {
  const l = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.95 }));
  for (const [name, left, right] of points) for (const [s, p] of [['LEFT', left], ['RIGHT', right]]) {
    l[LM[`${s}_${name}`]] = { x: 0.5 + p[0] * 0.0045, y: 0.95 - p[1] * 0.0045, z: side ? (s.toLowerCase() === side ? -0.2 : 0.2) : 0, visibility: 0.95 };
  }
  return l;
}
/** k: 0 standing, 1 at the bottom. cave moves the knees inward by that many cm. */
export function squatFront(k, { depth = 45, cave = 0, only = null, shift = 0, lean = 0 } = {}) {
  const hip = 89 - depth * k, both = (x, y, dx = 0) => [[x + dx, y], [-x + dx, y]], s = shift * k, top = s + lean * k;
  const knee = side => 13 + 3 * k + s / 2 * (side === 'left' ? 1 : -1) - (!only || only === side ? cave * k : 0);
  return place([['ANKLE', ...both(14, 4)], ['HEEL', ...both(14, 0)], ['FOOT_INDEX', ...both(17, 0)], ['KNEE', [knee('left'), 46 - 3 * k], [-knee('right'), 46 - 3 * k]], ['HIP', ...both(12, hip, s)],
    ['SHOULDER', ...both(18, hip + 50 - 8 * k, top)], ['ELBOW', ...both(24, hip + 25, top)], ['WRIST', ...both(24, hip + 10, top)], ['EAR', ...both(6, hip + 70 - 8 * k, top)]]);
}
export function squatSide(k, { knee = 85, lean = 40, heel = 0 } = {}) {
  const bend = (180 - knee) * k, shin = bend * 0.35, thigh = bend - shin, same = p => [p, [p[0] + 1, p[1]]];
  const kn = [42 * Math.sin(rad(shin)), 4 + 42 * Math.cos(rad(shin))], hip = [kn[0] - 43 * Math.sin(rad(thigh)), kn[1] + 43 * Math.cos(rad(thigh))], a = rad(lean * k);
  const sh = [hip[0] + 50 * Math.sin(a), hip[1] + 50 * Math.cos(a)];
  return place([['ANKLE', ...same([0, 4])], ['HEEL', ...same([-4, heel * k])], ['FOOT_INDEX', ...same([14, 0])], ['KNEE', ...same(kn)], ['HIP', ...same(hip)], ['SHOULDER', ...same(sh)],
    ['ELBOW', ...same([sh[0] + 20, sh[1] - 15])], ['WRIST', ...same([sh[0] + 40, sh[1] - 10])], ['EAR', ...same([sh[0] + 5, sh[1] + 18])]], 'left');
}
