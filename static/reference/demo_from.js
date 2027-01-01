/**
 * demo_from.js
 * Makes a demo from a coach's own recording: their best rep, drawn with the athlete's limb lengths.
 *
 * The side view says how far forward each joint is, the front view how far out, and both how high. Heights look
 * the same from either side, so they show which moment of one recording belongs to which of the other.
 */
import { openReplay } from './reference.js';
import { widthsOf } from '../demos/turn.js';

const LENGTH = { arm: [29, 25], leg: [43, 42, 15.8] }, TORSO = 50, NECK = 20, BODY = TORSO + 43 + 42, SHOULDER = 16, HIP = 9;
const AT = { left: { ear: 7, arm: [11, 13, 15], leg: [23, 25, 27, 31] }, right: { ear: 8, arm: [12, 14, 16], leg: [24, 26, 28, 32] } };
const MOVING = 16, RESTING_S = 0.4;    // poses in a rep, and how long to wait before the next
const CALM_MS = 70;                    // smoothing
const AWAY = 0.8, STILL_MS = 130, START_CM = 0.7; // the start position: this far from the bottom of a rep, where they move least
const SAME_PLACE_CM = 3;
const SAME_CM = 4, WORST_CM = 7;       // how alike heights have to be for the same moment of two recordings
const STILL_CM = 9, NEAR_FLOOR_CM = 14;
const SEEN = 0.5;
const ANKLE_UP = 6, HAND_UP = 2, TOE_UP = 1;

const other = s => (s === 'left' ? 'right' : 'left');
const minus = (a, b) => a.map((v, i) => v - b[i]), plus = (a, b, k = 1) => a.map((v, i) => v + b[i] * k), dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const size = v => Math.hypot(...v), along = (v, len) => { const d = size(v) || 1; return v.map(x => (x / d) * len); };
const mean = v => v.reduce((a, b) => a + b, 0) / v.length, share = (v, k) => [...v].sort((a, b) => a - b)[Math.min(v.length - 1, Math.floor(v.length * k))];
const r1 = v => Math.round(v * 10) / 10 + 0, half = (a, b) => a.map((v, i) => (v + b[i]) / 2);

/** Every frame as { t, at(joint) → [x, y, seen] }, in picture heights. */
function framesOf({ aspect, t, xy, vis }) {
  return Array.from(t, (time, f) => ({ t: time, at: j => [xy[(f * 33 + j) * 2] / 10000 * aspect, xy[(f * 33 + j) * 2 + 1] / 10000, vis[f * 33 + j] / 255] }));
}
const middleOf = (f, limb, i) => half(f.at(AT.left[limb][i]), f.at(AT.right[limb][i]));
const heightOf = f => middleOf(f, 'leg', 2)[1] - half(f.at(7), f.at(8))[1];
/** How high each joint is above the ankles, in centimetres. Both sides in one when they do the same. */
function heights(f, cm, alike) {
  const floor = middleOf(f, 'leg', 2)[1], up = p => (floor - p[1]) * cm, list = [['arm', 0], ['arm', 1], ['arm', 2], ['leg', 0], ['leg', 1]];
  return list.flatMap(([limb, i]) => (alike[limb] ? [up(middleOf(f, limb, i))] : ['left', 'right'].map(s => up(f.at(AT[s][limb][i])))));
}

/** The reps to choose from, best first: no faults if possible, then the most usual depth. */
function bestReps(reps) {
  const used = reps.filter(r => r.use && [r.start, r.bottom, r.end].every(Number.isFinite)), usual = used.length ? share(used.map(r => r.depth), 0.5) : 0;
  return used.sort((a, b) => a.faults.length - b.faults.length || Math.abs(a.depth - usual) - Math.abs(b.depth - usual));
}

/**
 * From the start position, through the rep and back to it. Recording a rep begins when they are already on the way down,
 * so this looks for where they were stillest, far from the bottom of the rep. cm: for one picture height
 */
function wholeRep(frames, rep, reps, cm) {
  const i = reps.indexOf(rep), from = reps[i - 1]?.bottom ?? -Infinity, to = reps[i + 1]?.bottom ?? Infinity;
  const joints = [...AT.left.arm, ...AT.right.arm, ...AT.left.leg, ...AT.right.leg], nearest = t => frames.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a)), bottom = nearest(rep.bottom);
  const apart = (f, g) => cm * Math.sqrt(mean(joints.map(j => { const [a, b, s] = f.at(j), [c, d, v] = g.at(j); return Math.min(s, v) > SEEN ? (a - c) ** 2 + (b - d) ** 2 : 0; })));
  const edge = (list, last) => {
    const d = list.map(f => apart(f, bottom)), far = Math.max(...d) * AWAY, out = list.filter((_, k) => d[k] >= far);
    if (!out.length || Math.max(...d) < 3) return null;
    const moves = out.map(f => apart(calm(frames, f.t - STILL_MS), calm(frames, f.t + STILL_MS))), rest = calm(frames, out[moves.indexOf(Math.min(...moves))].t);
    const off = list.map(f => apart(calm(frames, f.t), rest)), close = Math.min(...off) + START_CM;
    return list[last ? off.findLastIndex(v => v <= close) : off.findIndex(v => v <= close)];
  };
  const start = edge(frames.filter(f => f.t > from && f.t <= bottom.t), true), end = edge(frames.filter(f => f.t >= bottom.t && f.t < to), false);
  return start && end && end.t - start.t > 400 ? { from: start.t, to: end.t, bottom: bottom.t, gap: apart(calm(frames, start.t), calm(frames, end.t)) } : null;
}

/** A frame in the middle of its neighbours, so the figure doesn't shake. */
function calm(frames, t) {
  const near = frames.map(f => [f, Math.exp(-((f.t - t) ** 2) / (2 * CALM_MS ** 2))]).filter(([, w]) => w > 0.02);
  const use = near.length ? near : [[frames.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a)), 1]];
  return blend(use);
}
function blend(weighted) {
  const total = weighted.reduce((s, [, w]) => s + w, 0);
  const joints = Array.from({ length: 33 }, (_, j) => weighted.reduce((sum, [f, w]) => plus(sum, f.at(j), w / total), [0, 0, 0]));
  return { at: j => joints[j] };
}

/** The same moment in the other recording, and how different the heights were. */
function matching(frame, frames, cmA, cmB, alike) {
  const want = heights(frame, cmA, alike), off = frames.map(f => Math.sqrt(mean(heights(f, cmB, alike).map((v, i) => (v - want[i]) ** 2)))), best = Math.min(...off);
  return { frame: blend(frames.map((f, i) => [f, Math.exp(-(off[i] ** 2 - best ** 2) / (2 * SAME_CM ** 2))]).filter(([, w]) => w > 0.01)), off: best };
}

/** The joint between two points, kept on the side it was bent to. Short of reach, the far end gives way. */
function joinAt(a, b, [lenA, lenB], was) {
  const line = minus(b, a), d = Math.min(size(line), lenA + lenB - 0.01), u = along(line, 1), k = (lenA ** 2 - lenB ** 2 + d * d) / (2 * d);
  const out = minus(was, a), away = minus(out, along(u, dot(out, u))), h = Math.sqrt(Math.max(0, lenA ** 2 - k * k));
  return [plus(plus(a, u, k), along(size(away) > 0.01 ? away : [1, 0, 0], h)), plus(a, u, d)];
}

/** Which way they face: 1 to the right of the picture. Works standing, bent over and face down. */
function facing(frames) {
  const turn = f => {
    const up = minus(middleOf(f, 'arm', 0), middleOf(f, 'leg', 0)), ahead = minus(f.at(0), half(f.at(7), f.at(8))); // the face, as toes point backwards when kneeling
    return Math.sign(up[0] * ahead[1] - up[1] * ahead[0]);
  };
  return mean(frames.map(turn)) >= 0 ? 1 : -1;
}

/**
 * @param {Object} record - from draftFrom(), with replays. Its `extra` is a view that was only filmed
 * @param {Object} exercise - with the demo that was drawn for it
 * @returns {{demo: Object, front: boolean} | {problem: string}} front: whether the front view was used
 */
export function demoFrom(record, exercise) {
  const drawn = exercise.guide.drawn ?? exercise.guide.demo;
  if (drawn.props?.length || drawn.above) return { problem: "This demo has something in it besides the athlete, such as a chair, and that can't be made from a recording yet." };
  const views = Object.entries(record.views).map(([name, v]) => ({ name, reps: v.reps, side: v.side, replay: v.replay && openReplay(v) }));
  if (record.extra?.replay) views.push({ name: record.extra.view, reps: null, replay: openReplay({ ...record.extra, reps: [] }) });
  const from = name => views.find(v => v.name === name && v.replay), lateral = from('lateral'), front = from('anterior'), main = [lateral, front].find(v => v?.reps && bestReps(v.reps).length);
  if (!lateral || !main) return { problem: 'This needs a recording from the side.' };
  // Limbs that are drawn doing the same should, whatever the camera guessed about the hidden one
  const match = limb => (drawn.poses ? drawn.poses.every(p => p[`near${limb}`].length === p[`far${limb}`].length && p[`near${limb}`].every((q, i) => size(minus(q, p[`far${limb}`][i])) < 1)) : !exercise.dose.each_side);
  const alike = { arm: match('Arm'), leg: match('Leg') };
  const sideFrames = framesOf(lateral.replay), ahead = facing(sideFrames), nearest = ahead > 0 ? 'right' : 'left', near = exercise.dose.each_side && main.side ? main.side : nearest, far = other(near);
  const visible = mean(sideFrames.map(f => mean([...AT[nearest].arm, ...AT[nearest].leg.slice(0, 3)].map(j => f.at(j)[2]))));
  if (visible < SEEN) return { problem: "The side view didn't show enough of you." };

  // Centimetres for the side view, from the length of the body, then for the front from the same height
  const length = f => size(minus(middleOf(f, 'arm', 0), middleOf(f, 'leg', 0)).slice(0, 2)) + [0, 1].reduce((s, i) => s + size(minus(f.at(AT[nearest].leg[i]), f.at(AT[nearest].leg[i + 1])).slice(0, 2)), 0);
  const sideCm = BODY / share(sideFrames.map(length), 0.9), tall = share(sideFrames.map(heightOf), 0.9) * sideCm, upright = tall > BODY * 0.5;
  const frontFrames = front && framesOf(front.replay), frontCm = frontFrames && tall / share(frontFrames.map(heightOf), 0.9);
  const all = main === lateral ? sideFrames : frontFrames, tried = bestReps(main.reps).map(r => wholeRep(all, r, main.reps, main === lateral ? sideCm : frontCm)).filter(Boolean);
  // Recording stops as the last rep is counted, before they're all the way back
  const whole = tried.find(w => w.gap < SAME_PLACE_CM) ?? tried.sort((a, b) => a.gap - b.gap)[0];
  if (!whole) return { problem: "The start or end of that rep wasn't recorded." };
  const times = Array.from({ length: MOVING }, (_, i) => whole.from + ((whole.to - whole.from) * i) / (MOVING - 1));
  const moments = times.map(t => {
    const own = calm(all, t);
    if (main === lateral) return { side: own, ...(upright && front && frontCm > 0 && (({ frame, off }) => ({ front: frame, off }))(matching(own, frontFrames, sideCm, frontCm, alike))) };
    const { frame, off } = matching(own, sideFrames, frontCm, sideCm, alike);
    return { side: frame, front: own, off };
  });
  const agrees = moments.every(m => m.off !== undefined) && share(moments.map(m => m.off), 0.8) < WORST_CM;
  if (main === front && !agrees) return { problem: "The front and side recordings don't look like the same movement." };

  // Each bone's direction: [forward, down, outwards]
  const source = (limb, s) => (alike[limb] ? nearest : s === 'near' ? near : far);
  const bone = (m, limb, s, i) => {
    const from = AT[source(limb, s)][limb], [dx, dy] = minus(m.side.at(from[i + 1]), m.side.at(from[i])).map(v => v * sideCm);
    if (!agrees) return [dx * ahead, dy, 0];
    const across = who => { const j = AT[who][limb], way = Math.sign(m.front.at(AT[who].leg[0])[0] - m.front.at(AT[other(who)].leg[0])[0]) || 1; return (m.front.at(j[i + 1])[0] - m.front.at(j[i])[0]) * frontCm * way; };
    return [dx * ahead, dy, alike[limb] ? (across('left') + across('right')) / 2 : across(s === 'near' ? near : far)];
  };
  const usual = widthsOf(Array.isArray(drawn.wide) ? drawn.wide[0] : drawn.wide);
  const LIMBS = [['near', 'arm'], ['far', 'arm'], ['near', 'leg'], ['far', 'leg']];
  // Small differences between the start and the end are spread out, so the loop has no jump
  const raw = moments.map(m => ({
    trunk: minus(middleOf(m.side, 'arm', 0), middleOf(m.side, 'leg', 0)).slice(0, 2).map((v, i) => v * (i ? 1 : ahead)),
    head: minus(half(m.side.at(7), m.side.at(8)), middleOf(m.side, 'arm', 0)).slice(0, 2).map((v, i) => v * (i ? 1 : ahead)),
    root: middleOf(m.side, 'leg', 0).slice(0, 2).map((v, i) => v * sideCm * (i ? 1 : ahead)),
    bones: LIMBS.map(([s, limb]) => LENGTH[limb].map((_, i) => bone(m, limb, s, i))),
  }));
  const level = (v, i) => { const last = raw.at(-1), k = i / (MOVING - 1), fix = (now, a, z) => (Array.isArray(now) ? now.map((n, j) => fix(n, a[j], z[j])) : now - (z - a) * k); return Object.fromEntries(Object.keys(v).map(key => [key, fix(v[key], raw[0][key], last[key])])); };
  const smooth = raw.map(level);
  const bodies = smooth.map(b => {
    const chest = plus(b.root, along(b.trunk, TORSO));
    return { hip: b.root, chest, head: plus(chest, along(b.head, NECK)), limbs: LIMBS.map(([, limb], l) => LENGTH[limb].reduce((p, len, i) => [...p, plus(p.at(-1), along(b.bones[l][i], len))], [[...(limb === 'arm' ? chest : b.root), limb === 'arm' ? SHOULDER : HIP]])) };
  });

  // What stays on the floor stays in one place, and the body is moved to suit
  const track = (l, i) => bodies.map(b => b.limbs[l][i]), spread = list => Math.max(...[0, 1].map(a => share(list.map(p => p[a]), 0.95) - share(list.map(p => p[a]), 0.05)));
  const seenAt = (l, i) => moments.map(m => { const [s, limb] = LIMBS[l], [x, y] = m.side.at(AT[source(limb, s)][limb][i]); return [x * sideCm * ahead, y * sideCm]; });
  const lowest = Math.max(...LIMBS.flatMap(([, limb], l) => seenAt(l, limb === 'arm' ? 2 : 3).map(p => p[1])));
  const planted = LIMBS.map((_, l) => { const path = seenAt(l, 2); return spread(path) < STILL_CM && share(path.map(p => p[1]), 0.5) > lowest - NEAR_FLOOR_CM; });
  const ends = LIMBS.map((_, l) => l).filter(l => planted[l]);
  if (ends.length) {
    for (let again = 0; again < 3; again++) {
      const home = LIMBS.map((_, l) => track(l, 2).reduce((a, p) => plus(a, p, 1 / bodies.length), [0, 0, 0]));
      for (const b of bodies) {
        const by = ends.reduce((a, l) => plus(a, minus(home[l], b.limbs[l][2]), 1 / ends.length).slice(0, 2), [0, 0]);
        b.hip = plus(b.hip, by); b.chest = plus(b.chest, by); b.head = plus(b.head, by);
        b.limbs = b.limbs.map(limb => limb.map(p => [...plus(p.slice(0, 2), by), p[2]]));
      }
    }
  }
  const clear = ([, limb]) => (limb === 'arm' ? [[2, HAND_UP]] : [[2, ANKLE_UP], [3, TOE_UP]]);
  const under = l => Math.max(...clear(LIMBS[l]).flatMap(([i, up]) => track(l, i).map(p => p[1] + up)));
  const floor = Math.max(...(ends.length ? ends : LIMBS.map((_, l) => l)).map(under));
  const goals = LIMBS.map(([, limb], l) => {
    const drop = limb === 'leg' || planted[l] ? floor - under(l) : 0, fix = Math.abs(drop) < NEAR_FLOOR_CM ? drop : 0, home = track(l, 2).reduce((a, p) => plus(a, p, 1 / bodies.length), [0, 0, 0]);
    // A foot flat on the floor points along it
    const foot = limb === 'leg' ? bodies.map(b => minus(b.limbs[l][3], b.limbs[l][2])) : [], flat = planted[l] && limb === 'leg' && Math.abs(mean(foot.map(f => f[1]))) < 9;
    const toe = foot.length ? foot.reduce((a, f) => plus(a, f, 1 / foot.length), [0, 0, 0]) : null, lie = flat ? [...along([toe[0], toe[2]], 15), 0] : toe && along(toe, LENGTH.leg[2]);
    return { end: b => (planted[l] ? [home[0], flat ? floor - ANKLE_UP : home[1] + fix, home[2]] : plus(b.limbs[l][2], [0, fix, 0])), toe: planted[l] && toe ? (flat ? [lie[0], ANKLE_UP - TOE_UP, lie[1]] : lie) : null };
  });
  // A straight limb may be a little short of what it stands on, so the body goes towards it. Feet have the last word
  const order = [...ends].sort((a, b) => a - b);
  for (const b of bodies) for (let again = 0; again < 4; again++) for (const l of order) {
    const from = b.limbs[l][0], gap = minus(goals[l].end(b), from), most = LENGTH[LIMBS[l][1]][0] + LENGTH[LIMBS[l][1]][1] - 0.05, over = size(gap) - most;
    if (over <= 0) continue;
    const by = along(gap, over).slice(0, 2);
    b.hip = plus(b.hip, by); b.chest = plus(b.chest, by); b.head = plus(b.head, by);
    b.limbs = b.limbs.map(limb => limb.map(p => [...plus(p.slice(0, 2), by), p[2]]));
  }
  for (const b of bodies) b.limbs = b.limbs.map((p, l) => {
    const limb = LIMBS[l][1], [mid, end] = joinAt(p[0], goals[l].end(b), LENGTH[limb], p[1]);
    if (limb === 'arm') return [p[0], mid, end];
    const toe = plus(end, goals[l].toe ?? minus(p[3], p[2]));
    return [p[0], mid, end, [toe[0], Math.min(toe[1], floor - TOE_UP), toe[2]]];
  });

  const xs = bodies.flatMap(b => [b.head, ...b.limbs.flat()].map(p => p[0])), middle = (Math.min(...xs) + Math.max(...xs)) / 2, put = ([x, y]) => [r1(x - middle), r1(y - floor)];
  const names = LIMBS.map(([s, limb]) => `${s}${limb === 'arm' ? 'Arm' : 'Leg'}`);
  const poses = bodies.map(b => ({ head: put(b.head), trunk: [put(b.hip), put(b.chest)], ...Object.fromEntries(names.map((name, l) => [name, b.limbs[l].map(put)])) }));
  const wide = bodies.map(b => Object.fromEntries(names.map((name, l) => [name, agrees ? b.limbs[l].map(p => r1(name.startsWith('near') ? p[2] : -p[2])) : usual[name]])));
  // The start position again while they rest, and the far end of the rep second, as stills are taken there
  const beat = (whole.to - whole.from) / 1000 / (MOVING - 1), rest = Math.max(0, Math.round(RESTING_S / beat) - 1), low = Math.round((whole.bottom - whole.from) / 1000 / beat);
  const inTurn = [...poses.keys(), ...Array(rest).fill(0)], turned = [...inTurn.slice(low - 1), ...inTurn.slice(0, low - 1)];
  return { demo: { seconds: r1(beat * inTurn.length), poses: turned.map(i => poses[i]), wide: turned.map(i => wide[i]), ...(drawn.hold && { hold: drawn.hold }) }, front: agrees };
}
