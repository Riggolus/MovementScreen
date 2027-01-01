/**
 * range_overlay.js
 * Draws how much difference a coach allows over the replay of their own reps.
 */
import { LM } from '../analysis/joint_angles.js';
import { createReader, MEASURES } from '../exercises/measures.js';
import { LOOSE } from '../spine/back_tests.js';
import { label, line } from '../replay/curve_overlay.js';
import { poseAt } from '../replay/replay_data.js';
import { FAMILIES, amount, createTurn, familyOf, isCompared } from './reference.js';

const OK = '#34d399', OUT = '#f87171', RAD = Math.PI / 180;
const square = (pose, aspect) => pose.map(p => ({ ...p, z: 0, x: p.x * aspect }));

/** Measures every stored frame once, with the same code that judges reps. */
export function measureSegment(segment, view, { side, measure, from }, faults) {
  const names = [measure, ...faults.filter(isCompared).map(f => f.measure)].filter(m => MEASURES[m].views.includes(view));
  const read = createReader(names), turn = createTurn();
  return Array.from(segment.t, t => {
    const values = read(square(poseAt(segment, t), segment.aspect), t, side), depth = values[measure];
    if (depth === null || depth < from) turn.reset();
    return { t, values, depth, way: depth === null ? 'down' : turn.next(depth) };
  });
}

/** @returns {{fault, by}[]} what is outside the range at this moment */
export const outsideAt = (reference, frame, faults) => (frame.depth === null ? [] : faults.filter(reference.covers)
  .map(fault => ({ fault, by: reference.excess(fault, frame.values, frame.depth, frame.way) })).filter(o => o.by > 0));

const nearest = (frames, t) => frames.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a));

/**
 * @param {{frames, view, side, aspect, faults, reference: () => Object|null}} what
 * @returns {(ctx, {pose, time, place}) => void} for mountReplay()
 */
export function rangeOverlay({ frames, view, side, aspect, faults, reference }) {
  return (ctx, { pose, time, place }) => {
    const range = reference(), measure = range?.measure, has = m => faults.some(f => f.measure === m), frame = nearest(frames, time);
    if (!range || frame.depth === null) return;
    const l = square(pose, aspect), at = n => l[LM[n]], put = ([x, y]) => place({ x: x / aspect, y });
    const limit = (measure) => range.limit(measure, frame.depth, frame.way);
    const outside = outsideAt(range, frame, faults), isOut = family => outside.some(o => familyOf(o.fault.measure) === family);
    const area = (points, bad) => {
      ctx.fillStyle = `${bad ? OUT : OK}44`;
      ctx.beginPath(); points.forEach((p, i) => ctx[i ? 'lineTo' : 'moveTo'](...put(p))); ctx.closePath(); ctx.fill();
    };
    /** The trunk may be anywhere between two leans, in degrees from upright. */
    const fan = ([x, y], length, a, b, bad) => {
      const edge = d => [x + Math.sin(d * RAD) * length, y - Math.cos(d * RAD) * length];
      area([[x, y], ...Array.from({ length: 13 }, (_, i) => edge(a + (b - a) * i / 12))], bad);
      return edge;
    };

    /** Hinges and bridges: how much the knees bend, and for a bridge how far the hips open. */
    function legs({ shoulder, hip, knee, ankle, bent }) {
      const bad = isOut('knee_bend'), { knee_bend: now, hip_bend: hips } = frame.values;
      if (bent === null || now == null) return;
      for (const [a, b] of [[hip, knee], [knee, ankle]]) line(ctx, [put([a.x, a.y]), put([b.x, b.y])], bad ? OUT : OK, 4);
      const least = range.limit('knee_bend', frame.depth, frame.way, 'under');
      if (measure === 'trunk_lean') { label(ctx, `Knees bent ${Math.round(now)}°, ${least !== null && now < least ? `at least ${Math.round(least)}° needed` : `up to ${Math.round(bent)}° allowed`}`, bad ? OUT : OK); return; }
      const most = range.atEnd('hip_bend');
      if (hips != null) line(ctx, [put([shoulder.x, shoulder.y]), put([hip.x, hip.y]), put([knee.x, knee.y])], bad ? OUT : OK, 2, [5, 5]);
      label(ctx, bad ? `Knees bent ${Math.round(now)}°, at least ${Math.round(least)}° needed` : most === null || hips == null ? 'Inside your range' : `Hips ${Math.round(hips)}° from straight, ${Math.round(most)}° or less needed at the top`, bad ? OUT : OK);
    }
    /** Push-ups: the hips may be anywhere between two points, below and above the line of the body. */
    function straightBody({ hip, shoulder, end }) {
      const name = has('hip_sag') ? 'hip_sag' : 'hip_sag_knees', now = frame.values[name];
      const low = range.limit(name, frame.depth, frame.way), high = range.limit(name, frame.depth, frame.way, 'under');
      if (low === null || now == null) return;
      const front = Math.hypot(hip.x - shoulder.x, hip.y - shoulder.y), back = Math.hypot(hip.x - end.x, hip.y - end.y), bad = isOut('hip_line');
      const offset = degrees => degrees * RAD * front * back / (front + back), straight = shoulder.y + (end.y - shoulder.y) * front / (front + back);
      const lowest = [hip.x, straight + offset(low)], highest = [hip.x, straight + offset(high)], a = [shoulder.x, shoulder.y], b = [end.x, end.y];
      area([a, lowest, b, highest], bad);
      for (const p of [lowest, highest]) line(ctx, [put(a), put(p), put(b)], bad ? OUT : OK, 2, [5, 5]);
      label(ctx, bad ? `Hips ${now > low ? 'too low' : 'too high'}` : 'Hips in line', bad ? OUT : OK);
    }
    /** Rows: the trunk has to stay down, and the elbow has to come up to the dashed line. */
    function bentOver({ hip, shoulder, elbow, torso, way }) {
      const { trunk_lean: lean, trunk_rise: rise } = frame.values, arm = Math.hypot(elbow.x - shoulder.x, elbow.y - shoulder.y);
      const needed = range.reach * Math.max(30, lean) * RAD, up = [shoulder.x - way * Math.sin(needed) * arm, shoulder.y + Math.cos(needed) * arm];
      line(ctx, [put([shoulder.x, shoulder.y]), put(up)], OK, 2, [5, 5]);
      const least = range.limit('trunk_lean', frame.depth, frame.way, 'under'), most = range.limit('trunk_rise', frame.depth, frame.way);
      if (least === null) return;
      const rose = isOut('trunk_rise'), bad = rose || isOut('trunk_lean');
      // As upright as either check lets them be
      const highest = Math.max(least, most === null || rise == null ? -Infinity : lean + rise - most);
      const edge = fan([hip.x, hip.y], torso * 1.1, highest * way, Math.max(95, lean) * way, bad);
      line(ctx, [put([hip.x, hip.y]), put(edge(highest * way))], bad ? OUT : OK, 2, [5, 5]);
      label(ctx, rose ? `Body lifted ${Math.round(rise)}°, up to ${Math.round(most)}° allowed` : `Lean ${Math.round(lean)}°, at least ${Math.round(least)}° needed`, bad ? OUT : OK);
    }

    if (view === 'lateral') {
      const S = side === 'right' ? 'RIGHT' : 'LEFT', hip = at(`${S}_HIP`), shoulder = at(`${S}_SHOULDER`), most = limit('trunk_lean');
      const torso = Math.hypot(shoulder.x - hip.x, shoulder.y - hip.y), way = Math.sign(shoulder.x - hip.x) || 1;
      const bent = range.limit('knee_bend', frame.depth, frame.way), knee = at(`${S}_KNEE`), ankle = at(`${S}_ANKLE`);
      if (measure === 'arm_pull') { bentOver({ hip, shoulder, elbow: at(`${S}_ELBOW`), torso, way }); return; }
      if (measure === 'elbow_up') { straightBody({ hip, shoulder, end: has('hip_sag') && ankle.visibility > LOOSE ? ankle : knee }); return; }
      if (measure === 'trunk_lean' || measure === 'hip_lift') { legs({ shoulder, hip, knee, ankle, bent }); return; }
      if (most === null) return;
      const bad = isOut('trunk_lean');
      const edge = fan([hip.x, hip.y], torso * 1.1, 0, most * way, bad);
      line(ctx, [put([hip.x, hip.y]), put(edge(most * way))], bad ? OUT : OK, 2, [5, 5]);
      const heels = outside.find(o => familyOf(o.fault.measure) === 'heel_rise');
      label(ctx, heels ? `Heels ${amount(heels.fault.measure, heels.by)} past your range` : `Lean ${Math.round(frame.values.trunk_lean)}°, up to ${Math.round(most)}° allowed`, bad || heels ? OUT : OK);
      return;
    }
    const mid = n => ['x', 'y'].map(k => (at(`LEFT_${n}`)[k] + at(`RIGHT_${n}`)[k]) / 2);
    const [sx, sy] = mid('SHOULDER'), [hx, hy] = mid('HIP'), torso = Math.hypot(sx - hx, sy - hy), hips = Math.abs(at('LEFT_HIP').x - at('RIGHT_HIP').x);
    // Only the legs this exercise is about: in a split squat that's the front one
    for (const S of ['LEFT', 'RIGHT'].filter(x => has(`knee_outside_${x.toLowerCase()}`))) {
      const s = S.toLowerCase(), knee = at(`${S}_KNEE`), hip = at(`${S}_HIP`), ankle = at(`${S}_ANKLE`), toes = at(`${S}_FOOT_INDEX`), out = S === 'LEFT' ? 1 : -1;
      const lunge = has(`knee_inside_${s}`), inward = limit(lunge ? `knee_inside_${s}` : `knee_cave_${s}`), outward = limit(`knee_outside_${s}`), drop = ankle.y - hip.y;
      if (inward === null || outward === null || Math.abs(drop) < 0.01) continue;
      // The same lines the measures use: hip to ankle for inward, and the outer edge of the foot for outward
      const straight = hip.x + (ankle.x - hip.x) * (knee.y - hip.y) / drop;
      const a = lunge ? ankle.x - out * inward * torso : straight - out * inward * hips, b = out * Math.max(out * ankle.x, out * toes.x) + out * outward * torso, h = torso * 0.09;
      const bad = out * (knee.x - a) < 0 || out * (knee.x - b) > 0;
      area([[a, knee.y - h], [b, knee.y - h], [b, knee.y + h], [a, knee.y + h]], bad);
      for (const x of [a, b]) line(ctx, [put([x, knee.y - h]), put([x, knee.y + h])], bad ? OUT : OK, 2);
    }
    const lean = limit('side_lean'), measured = frame.values.side_lean;
    if (lean !== null && measured != null) {
      // Measured from how they stand, which is rarely perfectly upright
      const upright = Math.atan2(sx - hx, hy - sy) / RAD - measured;
      fan([hx, hy], torso, upright - lean, upright + lean, isOut('side_lean'));
    }
    if (range.reach !== null) for (const S of ['LEFT', 'RIGHT']) {
      const shoulder = at(`${S}_SHOULDER`), wrist = at(`${S}_WRIST`), y = shoulder.y - range.reach * torso;
      line(ctx, [put([wrist.x - torso * 0.2, y]), put([wrist.x + torso * 0.2, y])], OK, 2, [5, 5]);
    }
    label(ctx, outside.length ? `Outside: ${[...new Set(outside.map(o => FAMILIES[familyOf(o.fault.measure)].label.toLowerCase()))].join(', ')}` : 'Inside your range', outside.length ? OUT : OK);
  };
}
