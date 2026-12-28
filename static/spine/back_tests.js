/**
 * back_tests.js
 * Hip hinge, plank and cat-cow: side-on tests that follow the back outline.
 * back_ratings.js turns the measurements into ratings.
 *
 * Each session is driven by startSpineScan() and has the same shape as
 * createBaselineScan(): step, label, instruction, update(), finish().
 */
import { LM } from '../analysis/joint_angles.js';
import { createRepTracker } from '../analysis/reps.js';
import { measureRounding } from './baseline.js';
import { REASONS } from './outline.js';
import { roundingShapes, shapeOf } from './back_shape.js';
import { rateBackTest } from './back_ratings.js';
import { repCall, numberWord } from '../voice.js';

export const BACK_TESTS = {
  hinge:  { name: 'Hip Hinge', create: createHinge,
    hint: 'Stand side-on with your whole body in view, in fitted clothing. Let your arms hang clear of your back.' },
  plank:  { name: 'Plank', create: createPlank,
    hint: 'Set the phone low and side-on, with your head and feet in view. Come down when you want to finish, or if anything hurts.' },
  catcow: { name: 'Cat-Cow', create: createCatCow,
    hint: 'Set the phone low and side-on, with your whole body in view, in fitted clothing. Only move as far as is comfortable.' },
};
export const isBackTest = screen => screen in BACK_TESTS;

// ── Body position ─────────────────────────────────────────
const DEGREES = 180 / Math.PI;
const median = values => {
  const s = [...values].sort((a, b) => a - b), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const angleAt = (a, b, c) => {
  const turn = Math.abs(Math.atan2(a.y - b.y, a.x - b.x) - Math.atan2(c.y - b.y, c.x - b.x)) * DEGREES;
  return turn > 180 ? 360 - turn : turn;
};

export const LOOSE = 0.35; // joints near the edge of the picture are less certain, but still well placed

/**
 * Joint angles of the side nearest the camera, or null if part of it is hidden.
 * @param {number} aspect - picture width / height
 * @param {string} [nearSide] - 'left' or 'right' when already known
 * @param {boolean} [feetOptional] - also accept a body whose feet are out of the picture. The line of
 *   the body then goes through the knee, which is the same while the legs are straight, and knee is null
 * @returns {{side, lean, hip, knee, sag, armDrop, elbowDrop, elbowUp, armBack, kneeDrop, kneeSag}|null} lean is 0 upright and 90 level;
 *   sag is how far the hips are below (+) or above (-) a straight body, in degrees; drops are in torso lengths
 */
export function postureOf(landmarks, aspect, nearSide = null, feetOptional = false) {
  if (!landmarks) return null;
  const z = s => landmarks[LM[`${s}_SHOULDER`]].z + landmarks[LM[`${s}_HIP`]].z;
  const side = nearSide?.toUpperCase() ?? (z('LEFT') < z('RIGHT') ? 'LEFT' : 'RIGHT'); // smaller z is closer
  const at = name => { const l = landmarks[LM[`${side}_${name}`]]; return { x: l.x * aspect, y: l.y, seen: l.visibility > (feetOptional ? LOOSE : 0.5) }; };
  const [shoulder, hip, knee, ankle, elbow, wrist] = ['SHOULDER', 'HIP', 'KNEE', 'ANKLE', 'ELBOW', 'WRIST'].map(at);
  if (![shoulder, hip, knee].every(p => p.seen) || !(ankle.seen || feetOptional)) return null;
  const end = ankle.seen ? ankle : knee;
  const torso = Math.hypot(shoulder.x - hip.x, shoulder.y - hip.y);
  if (torso < 0.05) return null;
  // Where a straight line from shoulder to ankle passes the hip
  const upperArm = Math.hypot(elbow.x - shoulder.x, elbow.y - shoulder.y);
  const along = (hip.x - shoulder.x) / (end.x - shoulder.x || 1e-6);
  const below = hip.y > shoulder.y + (end.y - shoulder.y) * along;
  return {
    side: side.toLowerCase(),
    lean: Math.atan2(Math.abs(shoulder.x - hip.x), hip.y - shoulder.y) * DEGREES,
    hip: angleAt(shoulder, hip, knee),
    knee: ankle.seen ? angleAt(hip, knee, ankle) : null,
    sag: (180 - angleAt(shoulder, hip, end)) * (below ? 1 : -1),
    kneeSag: (180 - angleAt(shoulder, hip, knee)) * (hip.y > shoulder.y + ((knee.y - shoulder.y) * (hip.x - shoulder.x)) / (knee.x - shoulder.x || 1e-6) ? 1 : -1),
    armDrop: (Math.max(elbow.y, wrist.y) - shoulder.y) / torso,
    elbowDrop: (elbow.y - shoulder.y) / torso,
    elbowUp: elbow.seen && upperArm > 0.01 ? 1 - (elbow.y - shoulder.y) / upperArm : null,
    armBack: elbow.seen ? Math.atan2((elbow.x - shoulder.x) * Math.sign(hip.x - shoulder.x || 1), elbow.y - shoulder.y) * (180 / Math.PI) : null,
    kneeDrop: (knee.y - hip.y) / torso,
  };
}

/** Things every test shares: getting into position, and which side was filmed. */
const STALL_MS = 500; // the first picture can take seconds, which mustn't count as holding still

function createStart(holdMs, problemOf) {
  let since = null, last = -Infinity;
  const sides = { left: 0, right: 0 };
  return {
    /** @returns {{message: string|null, progress: number, since: number|null}} message is null when in position */
    check(frame, posture, now) {
      const message = !posture ? 'Step fully into frame' : frame.reason === 'notSide' ? 'Turn side-on to the camera' : problemOf(posture, frame);
      if (message) { since = null; return { message, progress: 0, since }; }
      if (now - last > STALL_MS) since = null;
      last = now;
      since ??= now;
      return { message: null, progress: Math.min(1, (now - since) / holdMs), since };
    },
    saw(posture) { if (posture) sides[posture.side]++; },
    get nearSide() { return sides.left >= sides.right ? 'left' : 'right'; },
  };
}
const result = (message, progress = 0, ok = false, extra = {}) => ({ message, progress, ok, done: false, ...extra });
const repsText = (count, target) => (target ? `Rep ${Math.min(count + 1, target)} of ${target}` : `Reps ${count}`);
const LOST_MS = 4000; // gone from view this long ends the recording

const round1 = v => Math.round(v * 10) / 10;
/** Whole-number-ish metrics, leaving out anything that couldn't be measured. */
const tidy = metrics => Object.fromEntries(Object.entries(metrics).filter(([, v]) => Number.isFinite(v)).map(([k, v]) => [k, round1(v)]));
const plainRep = (start, end, bottom) => ({ start: Math.round(start), end: Math.round(end), bottom: Math.round(bottom), findings: [] });

export function whyUnclear(frames) {
  const counts = {};
  for (const f of frames) if (f.reason) counts[f.reason] = (counts[f.reason] ?? 0) + 1;
  const [reason] = Object.entries(counts).sort((a, b) => b[1] - a[1])[0] ?? ['outline'];
  return REASONS[reason];
}

// ── Hip hinge ─────────────────────────────────────────────
const HINGED = 35, UPRIGHT = 15;

function createHinge({ target = 5, baseline = null } = {}) {
  const start = createStart(1000, p => (p.lean > UPRIGHT ? 'Stand up tall' : null));
  const reps = createRepTracker(), frames = [];
  let t0 = null, lastSeen = 0;
  return {
    get step() { return t0 === null ? 0 : 1; },
    get label() { return t0 === null ? 'Get ready' : 'Hip hinge'; },
    get instruction() {
      return t0 === null ? 'Stand side-on, tall and still.'
        : `Go. Push your hips back and bend forward with a flat back, then stand up. ${target ? `Do ${numberWord(target)}, slowly.` : ''}`;
    },
    get startedAt() { return t0; },
    update(frame, now, landmarks, aspect) {
      const posture = postureOf(landmarks, aspect);
      start.saw(posture);
      if (t0 === null) {
        const s = start.check(frame, posture, now);
        if (s.message) return result(s.message);
        if (s.progress >= 1) { t0 = now; lastSeen = now; }
        return result('Stand tall and hold still', s.progress, true);
      }
      if (!posture) return result('Step fully into frame', 0, false, { done: now - lastSeen > LOST_MS });
      lastSeen = now;
      const t = now - t0;
      frames.push({ t, lean: posture.lean, knee: posture.knee, curve: frame.curve, points: frame.points, reason: frame.reason });
      const finished = reps.update(t, posture.lean > HINGED), count = reps.count;
      return result(repsText(count, target), target ? count / target : 0, true,
        { say: finished ? repCall(count, target) : undefined, done: !!target && count >= target });
    },
    finish() {
      const deepest = reps.finish().map(r => {
        const inRep = frames.filter(f => f.t >= r.start && f.t <= r.end);
        const low = inRep.reduce((a, b) => (b.lean > a.lean ? b : a));
        const near = inRep.filter(f => f.lean > low.lean - 5);
        return { ...plainRep(r.start, r.end, low.t), lean: low.lean, knee: 180 - median(near.map(f => f.knee)) };
      });
      if (deepest.length === 0) return { problem: 'No hinges were seen. Bend further forward, and keep your whole body in view.' };
      const views = deepest.map(({ lean, knee, ...rep }) => rep);
      const bent = frames.filter(f => f.lean > HINGED), spine = baseline && measureRounding(bent, views, baseline);
      return {
        nearSide: start.nearSide, frameCount: frames.length, reps: views,
        metrics: tidy({ hingeLean: median(deepest.map(d => d.lean)), hingeKneeBend: median(deepest.map(d => d.knee)) }),
        ...(spine && { spine, shapes: roundingShapes(bent, views, baseline, spine) }),
      };
    },
  };
}

// ── Plank ─────────────────────────────────────────────────
const CALL_EVERY_S = 15, DOWN_MS = 1200, MIN_HOLD_MS = 3000, MAX_HOLD_MS = 5 * 60 * 1000;
const COMING_DOWN_MS = 700, ENDS_MS = 5000, MIN_FOR_CHANGE_MS = 12000, MIN_PART = 5;

function plankProblem(p) {
  if (p.lean < 55 || p.lean > 125) return 'Get into your plank';
  if (p.knee < 145) return 'Straighten your legs';
  if (p.armDrop < 0.3) return 'Lift up onto your forearms or hands';
  return p.hip < 135 ? 'Lower your hips into a straight line' : null;
}
export const clockText = ms => `${Math.floor(ms / 60000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, '0')}`;

function createPlank({ typical = Infinity } = {}) {
  const start = createStart(1000, plankProblem);
  const frames = [];
  let t0 = null, lastUp = 0, lastSeen = 0, called = 0, reached = false;
  return {
    get step() { return t0 === null ? 0 : 1; },
    get label() { return t0 === null ? 'Get ready' : 'Hold'; },
    get instruction() { return t0 === null ? 'Get into your plank, side-on to the camera.' : 'Go. Hold it for as long as you can with good form.'; },
    get startedAt() { return t0; },
    update(frame, now, landmarks, aspect) {
      const posture = postureOf(landmarks, aspect);
      start.saw(posture);
      if (t0 === null) {
        const s = start.check(frame, posture, now);
        if (s.message) return result(s.message);
        if (s.progress >= 1) { t0 = s.since; lastUp = lastSeen = now; }
        return result('Good. Hold still', s.progress, true);
      }
      const t = now - t0;
      if (posture) {
        lastSeen = now;
        if (!plankProblem(posture)) {
          lastUp = now;
          frames.push({ t, sag: posture.sag, curve: frame.curve, points: frame.points });
        }
      }
      // Being lost for a moment is tracking trouble, not the end of the plank
      const over = posture ? now - lastUp > DOWN_MS : now - lastSeen > LOST_MS;
      if (over && lastUp - t0 < MIN_HOLD_MS) { t0 = null; frames.length = 0; called = 0; reached = false; return result('Get into your plank'); }
      const seconds = Math.floor((lastUp - t0) / 1000), call = Math.floor(seconds / CALL_EVERY_S) * CALL_EVERY_S;
      let say = call > called ? `${call} seconds` : undefined;
      called = Math.max(called, call);
      if (!reached && seconds >= typical) { reached = true; say = `${seconds} seconds. That's a typical hold, so stop whenever you like.`; }
      return result(clockText(lastUp - t0), Math.min(1, seconds / (Number.isFinite(typical) ? typical : 60)), true, { say, done: over || t > MAX_HOLD_MS });
    },
    finish() {
      const held = frames.at(-1)?.t ?? 0;
      if (held < MIN_HOLD_MS) return { problem: 'No plank was held for long enough to measure.' };
      // The last moment is often already the way down
      const steady = frames.filter(f => f.t <= held - COMING_DOWN_MS);
      const ends = pick => [steady.filter(f => f.t <= ENDS_MS && Number.isFinite(pick(f))), steady.filter(f => f.t >= held - COMING_DOWN_MS - ENDS_MS && Number.isFinite(pick(f)))];
      const change = pick => {
        const [from, to] = ends(pick);
        return held < MIN_FOR_CHANGE_MS || from.length < MIN_PART || to.length < MIN_PART ? NaN : median(to.map(pick)) - median(from.map(pick));
      };
      const backChange = change(f => f.curve?.total), [first, last] = ends(f => f.curve?.total);
      return {
        nearSide: start.nearSide, frameCount: frames.length, reps: [],
        metrics: tidy({ plankHold: held / 1000, plankSag: median(steady.map(f => f.sag)), plankSagChange: change(f => f.sag), plankBackChange: backChange }),
        shapes: (Number.isFinite(backChange) ? [shapeOf('start', first), shapeOf('end', last)] : [shapeOf('hold', steady)]).filter(Boolean),
      };
    },
  };
}

// ── Cat-cow ───────────────────────────────────────────────
const MIN_SWING = 12;      // degrees between rounded and arched before it counts
const UNSEEN_MS = 1500;
const SETTLED_MS = 700, AROUND_MS = 200, MIN_CLEAR = 10;

function allFoursProblem(p) {
  return p.lean < 50 || p.lean > 130 || p.kneeDrop < 0.35 || p.armDrop < 0.5 || p.hip > 140 ? 'Get onto your hands and knees' : null;
}

/**
 * Counts cat-cow reps from the curve of the back, starting in either direction.
 * A rep is one end and then the other. Turning back only counts once it covers
 * a good share of the person's own movement, so a wobble isn't a rep.
 */
export function createSwings() {
  const first = [], second = [], ends = []; // `first` is whichever end they went to first
  const opening = [];
  let sign = 0, rest = null, going = null, high = null, low = null, settle = 0, widest = 0;
  const at = p => ({ t: p.t, v: p.v * sign });
  const needed = share => Math.max(MIN_SWING, widest * share);

  /** Decide which way they went first. From then on that direction is "up". */
  function open(t, v) {
    if (opening.length < 5) { opening.push(v); rest = median(opening); }
    if (!high || v > high.v) high = { t, v };
    if (!low || v < low.v) low = { t, v };
    if (high.v - low.v < MIN_SWING) return;
    const rose = high.v - rest, sank = rest - low.v, roseFirst = high.t < low.t ? rose >= MIN_SWING / 2 : sank < MIN_SWING / 2;
    sign = roseFirst ? 1 : -1;
    const start = roseFirst ? high : low;
    going = 'up';
    high = { t: start.t, v: start.v * sign };
    widest = high.v - rest * sign;
    low = null;
  }

  function finishRep(t) { second.push(low); ends.push(t); }

  return {
    get peaks() { return (sign < 0 ? second : first).map(at); },
    get dips() { return (sign < 0 ? first : second).map(at); },
    ends,
    /** @returns {boolean} true when a rep has just been completed */
    update(t, raw) {
      if (!sign) open(t, raw);
      if (!sign) return false;
      const v = raw * sign;
      if (going === 'up') {
        if (v > high.v) high = { t, v };
        widest = Math.max(widest, high.v - (low ? low.v : rest * sign));
        // Until they've been to both ends, only half of their range is known
        if (high.v - v < needed(first.length ? 0.5 : 0.7)) return false;
        first.push(high);
        going = 'down'; low = { t, v }; settle = t;
        return false;
      }
      if (v < low.v) {
        if (v < low.v - 1) settle = t;
        low = { t, v };
        if (ends.length === first.length) { second[second.length - 1] = low; ends[ends.length - 1] = t; } // went further after it was counted
      }
      const top = first.at(-1), counted = ends.length === first.length;
      widest = Math.max(widest, top.v - low.v);
      const turned = v - low.v >= needed(0.5);
      const completed = !counted && (turned || (t - settle >= SETTLED_MS && top.v - low.v >= needed(0.5)));
      if (completed) finishRep(t);
      if (turned) { going = 'up'; high = { t, v }; }
      return completed;
    },
  };
}

function createCatCow({ target = 5 } = {}) {
  const start = createStart(1200, (p, f) => allFoursProblem(p) ?? (f.curve ? null : f.reason === 'arm' ? 'Move your arm clear of your back' : "I can't see your back clearly"));
  const frames = [], recent = [];
  const swings = createSwings();
  let t0 = null, lastSeen = 0, lastClear = 0;
  return {
    get step() { return t0 === null ? 0 : 1; },
    get label() { return t0 === null ? 'Get ready' : 'Cat-cow'; },
    get instruction() {
      return t0 === null ? 'Get onto your hands and knees, side-on to the camera.'
        : `Go. Slowly round your back up, then let it sink down. ${target ? `Do that ${numberWord(target)} times.` : ''}`;
    },
    get startedAt() { return t0; },
    update(frame, now, landmarks, aspect) {
      const posture = postureOf(landmarks, aspect);
      start.saw(posture);
      if (t0 === null) {
        const s = start.check(frame, posture, now);
        if (s.message) return result(s.message);
        if (s.progress >= 1) t0 = lastSeen = lastClear = now;
        return result('Good. Hold still', s.progress, true);
      }
      // Looser than at the start: the joints shift a lot as the back moves
      if (posture && posture.lean > 45 && posture.lean < 135 && posture.kneeDrop > 0.25) lastSeen = now;
      else return result('Get onto your hands and knees', 0, false, { done: now - lastSeen > LOST_MS });
      const t = now - t0;
      frames.push({ t, curve: frame.curve, points: frame.points, reason: frame.reason });
      let finished = false;
      if (frame.curve) {
        lastClear = now;
        recent.push(frame.curve.total);
        if (recent.length > 5) recent.shift();
        finished = swings.update(t, median(recent));
      }
      const count = swings.ends.length;
      if (now - lastClear > UNSEEN_MS) return result(frame.reason === 'arm' ? 'Move your arm clear of your back' : "I can't see your back clearly", target ? count / target : 0);
      return result(repsText(count, target), target ? count / target : 0, true,
        { say: finished ? repCall(count, target) : undefined, done: !!target && count >= target });
    },
    finish() {
      const clear = frames.filter(f => f.curve);
      if (clear.length < MIN_CLEAR || clear.length < frames.length / 2) return { problem: `This couldn't be measured: ${whyUnclear(frames)}.` };
      const around = ({ t }) => clear.filter(f => Math.abs(f.t - t) <= AROUND_MS);
      const typical = (ends, region) => median(ends.map(e => median(around(e).map(f => f.curve[region]))));
      let { peaks, dips } = swings;
      if (peaks.length === 0 || dips.length === 0) {
        // Too little movement to pick out reps, which is itself worth recording
        const sorted = [...clear].sort((a, b) => a.curve.total - b.curve.total), at = q => sorted[Math.floor((sorted.length - 1) * q)];
        peaks = [at(0.95)]; dips = [at(0.05)];
      }
      // Kept as plain numbers so they survive backups. Shows whether reps agree or grow as the back loosens
      const perRep = Object.fromEntries(swings.ends.map((_, i) => [`catcowRep${i + 1}`,
        swings.dips[i] ? typical([swings.peaks[i]], 'total') - typical([swings.dips[i]], 'total') : NaN]));
      const range = region => typical(peaks, region) - typical(dips, region);
      return {
        nearSide: start.nearSide, frameCount: frames.length,
        reps: swings.ends.map((end, i) => plainRep(i ? swings.ends[i - 1] : 0, end, swings.peaks[i].t)),
        metrics: tidy({ catcowRange: range('total'), catcowLower: range('lower'), catcowUpper: range('upper'),
          catcowRounded: typical(peaks, 'total'), catcowArched: typical(dips, 'total'), ...perRep }),
        shapes: [shapeOf('rounded', peaks.flatMap(around)), shapeOf('arched', dips.flatMap(around))].filter(Boolean),
      };
    },
  };
}

// ── Saving ────────────────────────────────────────────────
/**
 * An ordinary assessment record.
 * @param {{sex?: string, ageRange?: string}} [profile] - some limits depend on these
 */
export function toRecord(screen, measured, extra, profile) {
  const { nearSide, frameCount, metrics, spine, shapes } = measured;
  const { reps, findings, worst_severity, limits } = rateBackTest(screen, measured, profile);
  return {
    screen_type: screen, screen_name: BACK_TESTS[screen].name, camera_angle: 'lateral',
    near_side: nearSide, lead_side: null, frame_count: frameCount,
    worst_severity, has_findings: findings.length > 0, findings, limits, stats: [],
    views: [{ label: 'Lateral', angle: 'lateral', near_side: nearSide, metrics, reps, ...(spine && { spine }), ...(shapes?.length && { back_shapes: shapes }) }],
    ...extra,
  };
}
