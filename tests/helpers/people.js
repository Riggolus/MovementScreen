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

const both = p => [p, [p[0] + 1, p[1]]];
/** Bent over with the `side` arm nearest the phone. rise: how far the chest comes up with the weight. */
export function rowPose(side) {
  return (k, { pull = 1, rise = 0 } = {}) => {
    const a = rad(65 - rise * k), hip = [-15, 80], sh = [hip[0] + 50 * Math.sin(a), hip[1] + 50 * Math.cos(a)], up = k * pull, ang = up * 1.6, e = [sh[0] - 29 * Math.sin(ang), sh[1] - 29 * Math.cos(ang)];
    const far = [[sh[0] - 8, sh[1] - 27], [10, 52]], sides = (n, f) => (side === 'left' ? [n, f] : [f, n]);
    return place([['SHOULDER', ...both(sh)], ['ELBOW', ...sides(e, far[0])], ['WRIST', ...sides([e[0], e[1] - 25], far[1])], ['HIP', ...both(hip)], ['KNEE', ...sides([-10, 42], [8, 46])], ['ANKLE', ...sides([-34, 8], [8, 5])], ['HEEL', ...sides([-38, 4], [4, 0])], ['FOOT_INDEX', ...sides([-24, 0], [22, 0])], ['EAR', ...both([sh[0] + 16, sh[1] + 9])]], side);
  };
}
const mix = (a, b, k) => a + (b - a) * k;
/** On their back, hips lifting from the floor to a straight line. */
export function bridgePose(k, { top = 1, far = 0 } = {}) {
  const sh = [-50, 9], an = [46 + far, 6], hip = [mix(0, -4, k * top), mix(9, 28, k * top)];
  const d = Math.hypot(an[0] - hip[0], an[1] - hip[1]), h = Math.sqrt(Math.max(0, 43 * 43 - (d / 2) ** 2)), ux = (an[0] - hip[0]) / d, uy = (an[1] - hip[1]) / d;
  return place([['SHOULDER', ...both(sh)], ['ELBOW', ...both([-24, 5])], ['WRIST', ...both([0, 4])], ['HIP', ...both(hip)], ['KNEE', ...both([(hip[0] + an[0]) / 2 - uy * h, (hip[1] + an[1]) / 2 + ux * h])], ['ANKLE', ...both(an)], ['HEEL', ...both([an[0], 1])], ['FOOT_INDEX', ...both([an[0] + 14, 1])], ['EAR', ...both([-68, 10])]], 'left');
}
export function pushUpPose(k, { depth = 1, sag = 0 } = {}) {
  const sh = [48, mix(55, 15, k * depth)], hand = [50, 2], up = mix(0.05, 1.05, k * depth), elbow = [sh[0] - 29 * Math.sin(Math.acos(1 - Math.min(1, up))), sh[1] - 29 * (1 - up)];
  const on = f => [-81 + (sh[0] + 81) * f, 11 + (sh[1] - 11) * f], hip = on(0.63);
  return place([['SHOULDER', ...both(sh)], ['ELBOW', ...both(elbow)], ['WRIST', ...both(hand)], ['HIP', ...both([hip[0], hip[1] - sag * k])], ['KNEE', ...both(on(0.31))], ['ANKLE', ...both(on(0))], ['HEEL', ...both([-86, 6])], ['FOOT_INDEX', ...both([-77, 0])], ['EAR', ...both([sh[0] + 18, sh[1] + 5])]], 'left');
}
/** Split stance. From the front the back foot is hidden. */
export function splitFront(side, k, { cave = 0 } = {}) {
  const l = squatFront(k, { depth: 35, cave, only: side }), s = side.toUpperCase(), o = side === 'left' ? 'RIGHT' : 'LEFT';
  for (const j of ['ANKLE', 'HEEL', 'FOOT_INDEX']) { l[LM[`${o}_${j}`]] = { ...l[LM[`${o}_${j}`]], y: l[LM[`${s}_${j}`]].y - 0.05, visibility: 0.1 }; }
  l[LM[`${o}_KNEE`]] = { ...l[LM[`${o}_KNEE`]], visibility: 0.4 };
  return l;
}
export function splitSide(side, k) {
  const hip = [-6, mix(82, 52, k)], leg = (ax, ay) => { const d = Math.hypot(ax - hip[0], ay - hip[1]), h = Math.sqrt(Math.max(0, 43 * 43 - (d / 2) ** 2)); return [(hip[0] + ax) / 2 + ((hip[1] - ay) / d) * h, (hip[1] + ay) / 2 + ((ax - hip[0]) / d) * h]; };
  const sides = (n, f) => (side === 'left' ? [n, f] : [f, n]);
  return place([['SHOULDER', ...both([-3, hip[1] + 50])], ['ELBOW', ...both([2, hip[1] + 22])], ['WRIST', ...both([4, hip[1]])], ['HIP', ...both(hip)], ['KNEE', ...sides(leg(30, 6), leg(-50, 17))], ['ANKLE', ...sides([30, 6], [-50, 17])], ['HEEL', ...sides([26, 2], [-54, 14])], ['FOOT_INDEX', ...sides([44, 1], [-41, 2])], ['EAR', ...both([0, hip[1] + 68])]], side);
}
/** A push-up on the knees, shins off the floor behind them. */
export function kneePushUpPose(k, { depth = 1, sag = 0 } = {}) {
  const up = mix(0.05, 1.05, k * depth), sh = [40, mix(58, 20, k * depth)], elbow = [sh[0] - 29 * Math.sin(Math.acos(1 - Math.min(1, up))), sh[1] - 29 * (1 - up)];
  const kn = [-44, 5], hip = [kn[0] + (sh[0] - kn[0]) * 0.46, kn[1] + (sh[1] - kn[1]) * 0.46 - sag * k];
  return place([['SHOULDER', ...both(sh)], ['ELBOW', ...both(elbow)], ['WRIST', ...both([42, 2])], ['HIP', ...both(hip)], ['KNEE', ...both(kn)], ['ANKLE', ...both([-76, 30])], ['HEEL', ...both([-80, 32])], ['FOOT_INDEX', ...both([-84, 20])], ['EAR', ...both([sh[0] + 18, sh[1] + 5])]], 'left');
}
/** Both hands from the shoulders to overhead. */
export function pressPose(k, { left = 1, right = 1, top = 1, lean = 0 } = {}) {
  const l = squatFront(0), torso = l[LM.LEFT_HIP].y - l[LM.LEFT_SHOULDER].y;
  for (const [s, share] of [['LEFT', left], ['RIGHT', right]]) {
    const sh = l[LM[`${s}_SHOULDER`]];
    l[LM[`${s}_WRIST`]] = { ...sh, y: sh.y - torso * (0.15 + 0.75 * k * share * top) };
    l[LM[`${s}_ELBOW`]] = { ...sh, y: sh.y + torso * (0.4 - 0.85 * k * share * top) };
  }
  for (const j of ['SHOULDER', 'EAR']) for (const s of ['LEFT', 'RIGHT']) l[LM[`${s}_${j}`]] = { ...l[LM[`${s}_${j}`]], x: l[LM[`${s}_${j}`]].x + lean * k };
  return l;
}
