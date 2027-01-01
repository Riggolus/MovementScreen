/**
 * camera-01.mjs
 * For batch-01: how each demo looks from every side, where the weights go, and what the camera checks in the exercises
 * that used to be only a demo and a timer. The limits are first choices, tried on simulated people only.
 */
import { side, straight, body, solid, sweep, round, mix, FEET, SWEEP } from './figure.mjs';

// ── Weights ───────────────────────────────────────────────
const both = kind => [{ kind, at: 'hands' }], across = kind => [{ kind, at: 'hands', turn: 'across' }], one = (kind, at) => [{ kind, at }], goblet = [{ kind: 'dumbbell', at: 'together', turn: 'up' }];
const BACK = 'Rest the bar on the muscle across your upper back, below the bone at the base of your neck. Your hands hold it tight and your elbows point down.';
const RACK = 'Rest the bar on the front of your shoulders, close to your throat. Your elbows point forward, and your fingers only keep it in place.';
const HIPS = 'Rest the weight in the crease of your hips, on a towel or pad, and keep hold of it.';

// ── Demos ─────────────────────────────────────────────────
const over = f => SWEEP.map(f), FLOOR_Y = -2;
export const ONE_LEG = sweep(4.5, k => side({ hip: [mix(0, -10, k), mix(-90.5, -89, k)], lean: mix(2, 76, k), arms: [mix(3, -2, k), mix(6, 2, k)], farLeg: { t: mix(-6, -98, k), s: mix(-10, -96, k) } }));
/** Arms straight down from the shoulders. */
const hang = (hip, lean, x = 0) => [hip[0] + 50 * Math.sin(lean * Math.PI / 180) + x, hip[1] - 50 * Math.cos(lean * Math.PI / 180) + 53.4, 19];
const atChest = (hip, lean) => { const r = lean * Math.PI / 180; return [hip[0] + 50 * Math.sin(r) + 17, hip[1] - 50 * Math.cos(r) + 16, 5]; };
const wideSquat = (armsOf, extra = {}) => ({ ...solid(3.5, over(k => { const hip = [mix(0, -14, k), mix(-82, -54, k)], lean = mix(2, 24, k); return body({ hip, lean, legs: { at: [0, -6, 36], turned: 42 }, arms: armsOf(hip, lean, k) }); })), ...extra });
const CLASP = (hip, lean) => ({ to: atChest(hip, lean), pole: [0, 1, 0.5] }), ON_BACK = (_, lean) => ({ up: [14, -22 + lean], fore: [184, -4 - lean * 0.4] }), RACKED = () => ({ up: [88 - 10, 70], fore: [200, -30] });
const sumoPull = kind => ({ ...solid(4, over(k => { const hip = [mix(0, -20, k), mix(-83, -52, k)], lean = mix(2, 52, k); return body({ hip, lean, legs: { at: [0, -6, 34], turned: 40 }, arms: { to: hang(hip, lean).map((v, i) => (i === 2 ? (kind === 'barbell' ? 13 : 5) : v)), pole: [0, 0, 1] } }); })), hold: kind === 'barbell' ? both('barbell') : [{ kind, at: 'together' }] });
/** Facing you, pressing. f(k) gives the directions of the upper arm and forearm. */
const press = (seconds, f, hold) => ({ ...solid(seconds, over(k => body({ arms: f(k) }))), hold });
const split = (o = {}) => sweep(4, k => side({ hip: [-6, mix(-79, -50, k)], lean: mix(2, 5, k), arms: [4, 8], legs: { at: [30, -6] }, farLeg: { at: [-50, -17], toe: [9, 15] }, ...o }));
// A lunge is a step, then down. The foot leaves the floor, and lands before the knee goes down
const swapLegs = p => ({ ...p, nearLeg: p.farLeg, farLeg: p.nearLeg });
const REVERSE = (() => {
  const at = (hip, lean, foot, toe = [9, 15]) => side({ hip, lean, farLeg: { at: foot, toe } });
  return [side({}), at([-5, -88], 3, [-34, -24], [11, 11]), at([-15, -79], 5, [-62, -17]), at([-20, -52], 8, [-64, -17]), at([-20, -52], 8, [-64, -17]), at([-15, -79], 5, [-62, -17]), at([-5, -88], 3, [-34, -24], [11, 11])];
})();
const FORWARD = (() => {
  const start = side({ hip: [-36, -90.5], legs: { at: [-36, -6] } }), at = (hip, lean, foot, rear, toe) => side({ hip, lean, legs: { at: foot }, farLeg: { at: rear, toe } });
  const step = at([-28, -89], 3, [-2, -22], [-36, -7], [15, 6]), land = at([-4, -76], 4, [42, -6], [-31, -15], [10, 14]), low = at([3, -52], 6, [42, -6], [-30, -17], [9, 15]);
  return [start, step, land, low, low, land, step];
})();
const alternating = (seconds, way) => { const once = way.filter((_, i) => i !== 4); return { seconds, poses: [...once, ...once.map(swapLegs)], wide: {} }; };
const curtsy = (() => {
  const at = (hip, lean, foot, toe) => body({ hip, lean, arms: { to: [hip[0] + 20, hip[1] - 32, 4], pole: [0, 0.7, 1] }, legs: { at: [0, -6, 11], turned: 8 }, farLegs: { at: foot, pole: [1, 0, -0.15], toe } }), on = [9, 15, 3];
  const stand = at([0, -90], 2, [0, -6, 11]), step = at([-4, -87], 4, [-22, -22, 2], [11, 11, 3]), land = at([-8, -79], 8, [-42, -17, -20], on), low = at([-14, -56], 14, [-42, -17, -24], on);
  return solid(4.2, [stand, step, land, low, low, land, step]);
})();
const marching = (() => {
  const r = -112 * Math.PI / 180, hip = [-50 - 50 * Math.sin(r), -9 + 50 * Math.cos(r)], DOWN = { at: [40, -6] }, half = { t: 140, s: 62 }, up = { t: 166, s: 82 }, at = (near, far) => side({ hip, lean: -112, neck: -90, arms: [86, 90], legs: near, farLeg: far });
  return round(4.8, at(DOWN, DOWN), at(half, DOWN), at(up, DOWN), at(half, DOWN), at(DOWN, DOWN), at(DOWN, half), at(DOWN, up), at(DOWN, half));
})();
/** Small steps, one heel at a time, out and back. */
const walkout = (() => {
  const at = (near, far, nearUp, farUp) => { const out = (near + far) / 2, top = mix(0.95, 0.55, (out - 38) / 36), lean = mix(-90, -112, top), r = lean * Math.PI / 180, leg = (x, up) => ({ at: [x, up ? -15 : -6], toe: [mix(15, 7, (x - 38) / 36), mix(5, -11, (x - 38) / 36)] }); return side({ hip: [-50 - 50 * Math.sin(r), -9 + 50 * Math.cos(r)], lean, neck: -90, arms: [86, 90], legs: leg(near, nearUp), farLeg: leg(far, farUp) }); };
  return round(7.2, at(38, 38), at(44, 38, 1), at(50, 44, 0, 1), at(56, 50, 1), at(62, 56, 0, 1), at(68, 62, 1), at(74, 68, 0, 1), at(74, 74), at(62, 74, 1), at(56, 62, 0, 1), at(46, 56, 1), at(38, 46, 0, 1));
})();
const inchworm = (() => {
  const X = -70, fold = (hip, lean, near, far = near, heel = -6) => side({ hip, lean, arms: { to: [near, FLOOR_Y] }, far: { to: [far, FLOOR_Y] }, legs: { at: [X, heel], toe: heel < -6 ? [13, 7] : [15, 5] } });
  const stand = side({ hip: [X, -90.5], legs: { at: [X, -6] } }), tip = side({ hip: [X - 8, -88.5], lean: 78, arms: [0, 2], legs: { at: [X, -6] } }), down = fold([X - 4, -86], 142, -34), one = fold([-62, -88.5], 140, -10, -26), two = fold([-44, -85], 130, 10, -4, -8), three = fold([-6, -62], 100, 48, 30, -10), plank = straight({ ankle: [X, -11], arms: { to: [61, FLOOR_Y] } });
  return round(11, stand, tip, down, one, two, three, plank, plank, three, two, down, tip);
})();
/** The chest sinks between the shoulder blades and comes up again, with the arms straight and the hips still. */
const bladePushUp = (() => {
  const at = k => { const p = straight({ up: 19, arms: { to: [50, FLOOR_Y] } }), [hip, chest] = p.trunk, shoulder = [chest[0], chest[1] + 0.5], bow = mix(9, -10, k), c = [mix(hip[0], shoulder[0], 0.72), mix(hip[1], shoulder[1], 0.72) + bow];
    const on = t => [(1 - t) ** 2 * hip[0] + 2 * t * (1 - t) * c[0] + t * t * shoulder[0], (1 - t) ** 2 * hip[1] + 2 * t * (1 - t) * c[1] + t * t * shoulder[1]].map(v => Math.round(v * 10) / 10);
    return { ...p, trunk: Array.from({ length: 9 }, (_, i) => on(i / 8)), head: [p.head[0], Math.round((p.head[1] + mix(-2, 3, k)) * 10) / 10] }; };
  return { seconds: 3.4, poses: [at(0), at(1)] };
})();
const hipSwitch = (() => {
  const UP = [[0.2, -1, 0], [0.2, -1, 0]], half = s => [[0.2, -0.8, s * 0.8], [0.2, -0.8, -s * 0.8]], fall = s => [[0.25, -0.12, s], [0.25, -0.12, -s]];
  const at = ([near, far]) => body({ hip: [0, -12], lean: -34, neck: -8, arms: { to: [-44, FLOOR_Y, 24], pole: [-1, 0, 0.5] }, legs: { at: [46, -6, 30], pole: near, toe: [6, -9, 4] }, farLegs: { at: [46, -6, 30], pole: far, toe: [6, -9, 4] } });
  return solid(6, [UP, half(1), fall(1), fall(1), half(1), UP, half(-1), fall(-1), fall(-1), half(-1)].map(at));
})();
const rockBack = sweep(4, k => { const a = mix(0, 36, k), r = a * Math.PI / 180; return side({ hip: [-20 - 43 * Math.sin(r), -4 - 43 * Math.cos(r)], lean: mix(84, 80, k), arms: { to: [30, -1] }, legs: { t: a, s: -98, toe: [5, 9] } }); });
/** Lying on one side and facing you, seen from a little above. What points at you is lower in the picture. */
/** Lying on one side, seen from above with the head at the top: in front of them is to the right. The top arm opens up towards the viewer, so it looks short halfway. */
const openBook = (() => {
  const HIP = [-8, -82], r1 = v => Math.round(v * 10) / 10;
  const reach = (from, k) => [0, 29, 54].map(d => [r1(from[0] + d * 0.98 * Math.cos(k * Math.PI * 0.94)), r1(from[1] - d * 0.12)]), leg = y => [HIP, [HIP[0] + 41, HIP[1] + 12 + y], [HIP[0] + 22, HIP[1] + 50 + y], [HIP[0] + 34, HIP[1] + 56 + y]];
  return { seconds: 6, above: true, poses: SWEEP.map(k => ({ head: [r1(HIP[0] + mix(3, -3, k)), HIP[1] - 70], trunk: [HIP, [HIP[0], HIP[1] - 50]], nearArm: reach([r1(HIP[0] - mix(0, 5, k)), HIP[1] - 47], k), farArm: reach([HIP[0] + 3, HIP[1] - 43], 0), nearLeg: leg(0), farLeg: leg(5) })) };
})();
const declined = { ...sweep(3.5, k => straight({ ankle: [-78, -50], up: mix(1, -12.5, k), arms: { to: [43, FLOOR_Y] }, neck: mix(88, 98, k) })), props: [[-98, 0], [-98, -39], [-66, -39], [-66, 0]].reduce((a, p) => [[...a[0], p]], [[]]) };
export const PUSH_UP = sweep(4, k => straight({ up: mix(19, 4.5, k), arms: { to: [38, FLOOR_Y] } }));
const OUT = (from, to, ahead = [20, 4]) => k => ({ up: [mix(from, to, k), mix(ahead[0], ahead[1], k)], fore: [mix(184, 176, k), 0] });
const IN = k => ({ up: [mix(12, 172, k), mix(38, 8, k) * (k > 0.5 ? 1 : 1)], fore: [mix(178, 177, k), 6] });
/** Hands in front with the elbows together, then out to the sides, then up. */
const ARNOLD = k => (k < 0.5 ? { up: [mix(8, 84, k * 2), mix(62, 16, k * 2)], fore: [mix(172, 180, k * 2), mix(-6, 0, k * 2)] } : { up: [mix(84, 173, k * 2 - 1), mix(16, 4, k * 2 - 1)], fore: [mix(180, 176, k * 2 - 1), 0] });
const pushPress = (() => { const at = (k, hip, lean = 2) => body({ hip, lean, arms: OUT(38, 172)(k) }), UP = [0, -90.5]; return { ...solid(3.6, [at(0, UP), at(0, [-5, -80]), at(0.35, UP), at(1, UP), at(1, UP), at(0.5, UP)]), hold: across('dumbbell') }; })();
/** Lying, with the hands over the elbows. */
const lyingPress = (hip, legs, o = {}) => ({ ...sweep(3.5, k => side({ hip, lean: -90, arms: [mix(180, 78, k), 180], legs })), hold: across('dumbbell'), ...o });
const BENCH = [[[-80, 0], [-80, -41], [10, -41], [10, 0]]];

/** id: { demo?, hold?, wide?, weight? }. wide {} is the usual width of a standing body. */
export const SHOW = {
  'box-squat': { wide: {} },
  'dumbbell-squat': { wide: {}, hold: both('dumbbell') },
  'front-squat': { wide: { nearArm: [16, 19, 17], farArm: [-16, -19, -17] }, hold: one('barbell', 'rack'), weight: RACK },
  'back-squat': { wide: { nearArm: [16, 24, 27], farArm: [-16, -24, -27] }, hold: one('barbell', 'back'), weight: BACK },
  'heel-elevated-squat': { wide: {} },
  'dumbbell-split-squat': { demo: split(), wide: {}, hold: both('dumbbell') },
  'good-morning': { wide: { nearArm: [16, 18, -8], farArm: [-16, -18, 8] } },
  'barbell-good-morning': { wide: { nearArm: [16, 24, 27], farArm: [-16, -24, -27] }, hold: one('barbell', 'back'), weight: BACK },
  'stiff-leg-deadlift': { wide: {}, hold: both('barbell') },
  'barbell-deadlift': { wide: {}, hold: both('barbell') },
  'kettlebell-deadlift': { wide: { nearArm: [16, 12, 4], farArm: [-16, -12, -4], nearLeg: [9, 15, 15, 20], farLeg: [-9, -15, -15, -20] }, hold: one('kettlebell', 'together') },
  'trap-bar-deadlift': { wide: { nearArm: [16, 20, 22], farArm: [-16, -20, -22] }, hold: both('trap bar') },
  'staggered-deadlift': { wide: {}, hold: both('dumbbell') },
  'weighted-glute-bridge': { hold: one('dumbbell', 'hips'), weight: HIPS },
  'close-push-up': { demo: PUSH_UP }, 'decline-push-up': { demo: declined },
  'neutral-press': { demo: press(4, IN, both('dumbbell')) },
  'arnold-press': { demo: press(4.4, ARNOLD, across('dumbbell')) },
  'bent-over-row': { wide: {}, hold: across('dumbbell') },
  'sumo-squat': { demo: wideSquat(CLASP) },
  'reverse-lunge': { demo: round(4.4, ...REVERSE), wide: {} }, 'forward-lunge': { demo: round(4.4, ...FORWARD), wide: {} },
  'walking-lunge': { wide: {} }, 'step-up': { wide: {} }, 'bulgarian-split-squat': { wide: {} }, 'curtsy-lunge': { demo: curtsy },
  'single-leg-sit-to-stand': { wide: {} }, 'single-leg-balance': { wide: {} },
  'marching-bridge': { demo: marching }, 'hamstring-walkout': { demo: walkout },
  'kettlebell-sumo-deadlift': { demo: sumoPull('kettlebell') }, 'sumo-deadlift': { demo: sumoPull('barbell') },
  'floor-press': { demo: lyingPress([0, -9], { at: [38, -6] }) },
  'dumbbell-bench-press': { demo: lyingPress([0, -49], { at: [33, -6] }, { props: BENCH }) },
  'push-press': { demo: pushPress },
  'single-arm-press': { demo: { ...solid(3.5, over(k => body({ arms: OUT(38, 172)(k), farArms: { up: [8, 4], fore: [6, 12] } }))), hold: [{ kind: 'dumbbell', at: 'near', turn: 'across' }] } },
  'band-pulldown': { hold: [{ kind: 'band', at: 'hands', to: [60, -190, 0] }] }, 'band-face-pull': { hold: [{ kind: 'band', at: 'hands', to: [100, -158, 0] }] },
  'straight-arm-pulldown': { hold: [{ kind: 'band', at: 'hands', to: [88, -192, 0] }] }, 'pallof-press': { wide: { nearArm: [16, 15, 2], farArm: [-16, -15, -2] }, hold: [{ kind: 'band', at: 'near', to: [44, -128, 95] }] },
  'chest-supported-row': { hold: both('dumbbell') }, 'renegade-row': { hold: both('dumbbell') },
  'biceps-curl': { wide: {}, hold: across('dumbbell') }, 'hammer-curl': { wide: {}, hold: both('dumbbell') },
  'triceps-extension': { wide: { nearArm: [16, 13, 4], farArm: [-16, -13, -4] }, hold: goblet },
  'farmer-carry': { wide: {}, hold: both('kettlebell') },
  'lateral-raise': { demo: { ...solid(3, over(k => body({ arms: { up: [mix(8, 86, k), 6], fore: [mix(5, 82, k), 8] } }))), hold: both('dumbbell') } },
  'band-pull-apart': { demo: { ...solid(3, over(k => body({ arms: { up: [mix(70, 88, k), mix(74, 12, k)], fore: [mix(70, 90, k), mix(86, 8, k)] } }))), hold: both('band') } },
  'shoulder-pass-through': { wide: { nearArm: [16, 30, 42], farArm: [-16, -30, -42] }, hold: both('band') },
  'single-leg-calf-raise': { wide: {} }, 'scapular-push-up': { demo: bladePushUp }, inchworm: { demo: inchworm }, 'deep-squat-hold': { wide: {} }, 'hip-switch': { demo: hipSwitch }, 'rock-back': { demo: rockBack }, 'open-book': { demo: openBook },
  'high-knees': { wide: {} }, 'forward-fold': { wide: {} },
};

// ── What the camera checks ────────────────────────────────
const LOW = 'Phone between floor and knee height, about 2.5 m away, with all of you in the picture. Lie side-on.', MID = 'Phone at about hip height, 2.5 m away. Stand side-on, with your whole body in view.', FACE = 'Phone at about hip height, 2.5 m away, facing you, with your whole body in view.', HIGH = 'Phone at about hip height, 3 m away, with space above your head for your hands.', EITHER = 'Phone at about hip height, 2.5 m away, with your whole body in view.', STAND_ON = 'Phone at about hip height, 2.5 m away. From the side, keep your {side} leg nearest the phone.';
const fault = (id, name, cue, measure, limits, more = {}) => ({ id, name, cue, measure, ...limits, during: 'bottom', ...more });
const SHORT = (measure, under, cue = 'A little further, if it\'s comfortable.', id = 'short') => fault(id, 'Stopped early', cue, measure, { under }, { during: 'peak' });
const LEANS = [fault('lean-left', 'Leaned to your left', 'Keep your shoulders level. You leaned to your left.', 'side_lean', { over: 'lateral_flexion_moderate' }, { now: 'Shoulders level' }), fault('lean-right', 'Leaned to your right', 'Keep your shoulders level. You leaned to your right.', 'side_lean', { under: '-lateral_flexion_moderate' }, { now: 'Shoulders level' })];
const KNEE_IN = fault('knee-in', '{Side} knee moved inward', 'Push your {side} knee out over your toes.', 'knee_inside_{side}', { over: 0.12 }, { now: 'Knee out' });
const CHEST = (over, extra = {}) => fault('chest-down', 'Chest dropped forward', 'Keep your chest up.', 'trunk_lean', { over }, { now: 'Chest up', ...extra });
const WRISTS = fault('wrists', 'Hands not over your elbows', 'Keep your hands right over your elbows.', 'forearm_tilt', { over: 28 });
const rep = (measure, tried_at, up_at, down_at) => ({ measure, tried_at, up_at, down_at });
const at = (measure, limits, say, more = {}) => ({ measure, ...limits, say, ...more });
const SIDE_VIEW = ['lateral'], FRONT_VIEW = ['anterior'], TWO = ['anterior', 'lateral'];
const TALL = at('knee_bend', { max: 35 }, 'Stand up tall', { view: 'lateral' });
const held = (id, name, cue, measure, limits) => ({ id, name, cue, measure, ...limits, during: 'hold' });
const reps = (sets, n, rest_s, each_side) => ({ sets, reps: n, ...(each_side && { each_side }), rest_s });
const LINE = (sag = 'hip_sag') => [held('hips-low', 'Hips dropped', 'Lift your hips a little.', sag, { over: 14 }), held('hips-high', 'Hips lifted', 'Lower your hips a little.', sag, { under: -16 })];
const PLANK = [at('trunk_lean', { min: 50, max: 125 }, 'Get into a high plank'), at('elbow_drop', { min: 0.3 }, 'Push up onto your hands')];
/** The legs move in these, so only the trunk is judged. */
const TRUNK_LINE = [held('hips-high', 'Hips lifted', 'Lower your hips a little.', 'hips_up', { over: -0.05 }), held('hips-low', 'Hips dropped', 'Lift your hips a little.', 'hips_up', { under: -0.62 })];
const BRIDGED = [at('trunk_lean', { min: 65, max: 130 }, 'Lie on your back'), at('hips_up', { min: 0.2 }, 'Lift your hips into a bridge')];
const HIPS_DROP = held('hips-drop', 'Hips dropped', 'Lift your hips again.', 'hips_up', { under: 0.27 });
const LUNGE = { views: TWO, camera: STAND_ON, faults: [KNEE_IN, ...LEANS, CHEST(38), SHORT('hips_low', 0.2, 'A little lower, if it\'s comfortable.', 'shallow')], position: [TALL], reps: { anterior: rep('hips_low', 0.07, 0.11, 0.15), lateral: rep('hips_low', 0.07, 0.11, 0.15) }, more: { loose_angle: true, one_leg: true } };
/** Either leg can be in front, so nothing is said about one knee. */
const TURNS = { ...LUNGE, camera: EITHER, faults: [...LEANS, CHEST(38), SHORT('hips_low', 0.2, 'A little lower, if it\'s comfortable.', 'shallow')], more: { loose_angle: true } };
/** With the feet wide, a line from hip to foot is already slanted, so the knees are compared with the feet. */
const WIDE_KNEES = [
  fault('knees-in', 'Both knees moved inward', 'Push your knees out over your toes.', 'knee_inside_both', { over: 0.1 }, { now: 'Knees out' }),
  fault('left-knee-in', 'Left knee moved inward', 'Push your left knee out over your toes.', 'knee_inside_left', { over: 0.1 }, { now: 'Left knee out', unless: 'knees-in' }),
  fault('right-knee-in', 'Right knee moved inward', 'Push your right knee out over your toes.', 'knee_inside_right', { over: 0.1 }, { now: 'Right knee out', unless: 'knees-in' }),
  fault('shift-left', 'Weight shifted to your left', 'Keep your weight even on both feet. You moved to your left.', 'hip_shift', { over: 'hip_shift_moderate' }, { now: 'Shift right' }),
  fault('shift-right', 'Weight shifted to your right', 'Keep your weight even on both feet. You moved to your right.', 'hip_shift', { under: '-hip_shift_moderate' }, { now: 'Shift left' }), ...LEANS];
/** From the side the thighs of a wide stance point at the phone, so the knee angle can't be used. Hip height can. */
const SUMO_PULL = { views: TWO, camera: 'Phone at knee height, about 2.5 m away, with your whole body in view.', dose: reps(2, 8, 60), start: 'Go. Hips back, knees out, down to the floor.', missed: 'Not far enough to count. Go down to the floor.', position: [at('trunk_lean', { max: 20 }, 'Stand up tall', { view: 'lateral' })],
  reps: { anterior: rep('hip_drop', 0.08, 0.12, 0.17), lateral: rep('trunk_lean', 20, 25, 33) },
  faults: [...WIDE_KNEES, fault('hips-high', 'Hips too high', 'Bend your knees more, and keep your chest higher.', 'trunk_lean', { over: 72 }, { now: 'Chest higher' }), fault('upright', 'Hips going down, not back', 'Push your hips back a little more.', 'trunk_lean', { under: 36 })] };
const HANDS = { views: FRONT_VIEW, camera: HIGH };

/**
 * id: { like } copies the checks of another exercise, or { views, camera, start, missed?, position, reps?, faults, more?, dose? }.
 * Without reps it's a hold, and keeps its length.
 */
export const CAMERA = {
  'wall-sit': { views: SIDE_VIEW, camera: 'Phone at knee height, about 2.5 m away, side-on.', start: 'Go. Hold it there.', position: [at('knee_bend', { min: 50 }, 'Slide down the wall')], faults: [held('high', 'Sliding up', 'Slide down a little, if your knees are comfortable.', 'knee_bend', { under: 65 }), held('leaning', 'Back came off the wall', 'Put your back flat against the wall.', 'trunk_lean', { over: 22 })] },
  'sumo-squat': { views: TWO, camera: EITHER, dose: reps(2, 8, 60), start: 'Go. Down between your feet.', position: [at('trunk_lean', { max: 22 }, 'Stand up tall', { view: 'lateral' })], reps: { anterior: rep('hip_drop', 0.07, 0.11, 0.15), lateral: rep('hips_low', 0.07, 0.11, 0.15) },
    faults: [...WIDE_KNEES, fault('heels-up', 'Heels came up', 'Keep your heels down.', 'heel_rise', { over: 'heel_rise_mild' }, { now: 'Heels down' }), CHEST('squat_trunk_lean_moderate'), SHORT('hip_drop', 0.21, 'A little lower, if it\'s comfortable.', 'shallow-front'), SHORT('hips_low', 0.21, 'A little lower, if it\'s comfortable.', 'shallow-side')] },
  'reverse-lunge': { ...LUNGE, start: 'Go. Step back, down, and stand.' }, 'forward-lunge': { ...LUNGE, start: 'Go. Step forward, down, and push back.' },
  'bulgarian-split-squat': { like: 'split-squat', start: 'Go. Straight down and up.' },
  'curtsy-lunge': { views: FRONT_VIEW, camera: FACE, start: 'Go. Cross behind, down, and stand.', position: [], reps: { anterior: rep('hips_low', 0.07, 0.11, 0.15) }, faults: [KNEE_IN, ...LEANS, SHORT('hips_low', 0.2, 'A little lower, if it\'s comfortable.')], more: { one_leg: true } },
  'step-up': { views: SIDE_VIEW, camera: 'Phone at about hip height, 3 m away. Stand side-on, with the step in view and your {side} leg nearest the phone.', start: 'Go. Push through the top foot.', missed: 'Stand all the way up on the step.', position: [at('knee_bend', { min: 45 }, 'Put your {side} foot on the step')], reps: { lateral: rep('stand_up', 48, 52, 62) },
    faults: [SHORT('stand_up', 70, 'Stand all the way up before you step down.'), CHEST(32)], more: { back: 'none' } },
  'single-leg-sit-to-stand': { views: TWO, camera: STAND_ON, start: 'Go. Sit back slowly on one leg, then stand.', position: [TALL], reps: { anterior: rep('hip_drop_{side}', 0.07, 0.11, 0.15), lateral: rep('knee_bend', 42, 50, 65) }, faults: [KNEE_IN, ...LEANS, CHEST(50), SHORT('knee_bend', 80, 'All the way down to the seat, if you can.')], more: { one_leg: true, loose_angle: true } },
  'single-leg-balance': { views: FRONT_VIEW, camera: FACE, start: 'Go. Stay tall.', position: [at('foot_lift_{side}', { min: 0.12 }, 'Stand on your {side} leg and lift the other foot')], faults: [held('hip-drop', 'Other hip dropped', 'Keep your hips level.', 'hip_fall_{side}', { over: 9 }), held('leaning', 'Leaned to one side', 'Stand tall, with your shoulders over your foot.', 'tilt', { over: 10 })] },
  'single-leg-glute-bridge': { like: 'glute-bridge', camera: `${LOW} Keep your {side} leg nearest the phone.`, dose: reps(2, 8, 45, true) },
  'hip-thrust': { views: SIDE_VIEW, camera: 'Phone at about knee height, 2.5 m away, side-on, with the bench and your feet in view.', dose: reps(2, 10, 60), start: 'Go. Drive your hips up.', missed: 'Not high enough to count. Lift your hips further.', position: [at('hip_bend', { min: 40 }, 'Lower your hips towards the floor')], reps: { lateral: rep('hips_rise', 0.55, 0.62, 0.8) },
    faults: [fault('hips-short', 'Hips not all the way up', 'Lift your hips until they are level with your shoulders.', 'hip_bend', { over: 20 }, { now: 'Higher' }), fault('feet-far', 'Feet too far away', 'Bring your feet a little closer.', 'knee_bend', { under: 60 })], more: { on_floor: true, back: 'none' } },
  'marching-bridge': { views: SIDE_VIEW, camera: LOW, start: 'Go. March slowly.', position: BRIDGED, faults: [HIPS_DROP], more: { back: 'none' } },
  'hamstring-walkout': { views: SIDE_VIEW, camera: LOW, start: 'Go. Small steps out, then back in.', position: [BRIDGED[0], at('hips_up', { min: 0.12 }, 'Lift your hips into a bridge')], faults: [held('hips-drop', 'Hips dropped', 'Lift your hips again.', 'hips_up', { under: 0.16 })], more: { back: 'none' } },
  'kettlebell-sumo-deadlift': SUMO_PULL, 'sumo-deadlift': { ...SUMO_PULL, dose: reps(2, 6, 90) },
  'wall-push-up': { views: SIDE_VIEW, camera: MID, dose: reps(2, 10, 45), start: 'Go. Chest to the wall.', position: [at('elbow_bend', { max: 40 }, 'Straighten your arms, with your hands on the wall'), at('arm_raise', { min: 45 }, 'Put your hands on the wall')], reps: { lateral: rep('elbow_bend', 40, 48, 65) }, faults: [fault('hips-low', 'Hips dropped', 'Keep your hips in line. They dropped.', 'hip_sag', { over: 16 }, { now: 'Hips in line' }), fault('hips-high', 'Hips pushed back', 'Keep one straight line from head to heels.', 'hip_sag', { under: -20 }, { now: 'Hips in line' }), SHORT('elbow_bend', 75)] },
  'decline-push-up': { like: 'push-up', dose: reps(2, 6, 60) },
  'pike-push-up': { views: SIDE_VIEW, camera: LOW.replace(' Lie side-on.', ' Turn side-on.'), dose: reps(2, 6, 60), start: 'Go. Head towards the floor.', position: [at('hip_bend', { min: 55 }, 'Walk your feet in and lift your hips'), at('elbow_bend', { max: 45 }, 'Straighten your arms')], reps: { lateral: rep('elbow_bend', 45, 50, 62) }, faults: [fault('hips-low', 'Hips dropped', 'Keep your hips high.', 'hip_bend', { under: 50 }, { now: 'Hips high' }), SHORT('elbow_bend', 70)], more: { on_floor: true } },
  'floor-press': { views: SIDE_VIEW, camera: LOW, dose: reps(2, 8, 60), start: 'Go. Lower slowly.', position: [at('trunk_lean', { min: 65, max: 120 }, 'Lie on your back'), at('elbow_bend', { max: 40 }, 'Press the weights up')], reps: { lateral: rep('elbow_bend', 40, 48, 62) }, faults: [WRISTS, SHORT('elbow_bend', 72, 'Lower until your upper arms touch the floor.')], more: { on_floor: true, back: 'none' } },
  'dumbbell-bench-press': { views: SIDE_VIEW, camera: 'Phone at about bench height, 2.5 m away, side-on, with all of you in the picture.', dose: reps(2, 8, 60), start: 'Go. Lower slowly.', position: [at('trunk_lean', { min: 65, max: 120 }, 'Lie on the bench'), at('elbow_bend', { max: 40 }, 'Press the weights up')], reps: { lateral: rep('elbow_bend', 40, 48, 62) }, faults: [WRISTS, SHORT('elbow_bend', 75, 'Lower the weights a little further, if your shoulders are comfortable.')], more: { on_floor: true, back: 'none' } },
  'push-press': { like: 'overhead-press', start: 'Go. Dip, drive and press.', dose: reps(2, 6, 90) },
  'single-arm-press': { ...HANDS, dose: reps(2, 8, 45, true), start: 'Go. Press up.', missed: 'Not high enough to count. Press all the way up.', position: [at('hand_up_{side}', { min: -0.35, max: 0.45 }, 'Bring the weight to your {side} shoulder')], reps: { anterior: rep('hand_up_{side}', 0.5, 0.55, 0.65) }, faults: [...LEANS, SHORT('hand_up_{side}', 0.75, 'Press all the way up until your arm is straight.', 'short-press')] },
  'bench-dip': { views: SIDE_VIEW, camera: MID.replace('Stand side-on', 'Turn side-on'), dose: reps(2, 8, 60), start: 'Go. Elbows straight back.', position: [at('elbow_bend', { max: 45 }, 'Straighten your arms')], reps: { lateral: rep('elbow_bend', 42, 46, 56) }, faults: [fault('deep', 'Too low', 'Stay shallow. Stop before your elbows are level with your shoulders.', 'elbow_up', { over: 0.95 }, { now: 'Not so low' }), fault('hips-far', 'Hips far from the seat', 'Keep your hips close to the seat.', 'trunk_lean', { over: 25 }), SHORT('elbow_bend', 62)], more: { on_floor: true } },
  'band-pulldown': { views: SIDE_VIEW, camera: MID.replace('Stand side-on', 'Kneel side-on'), dose: reps(2, 10, 45), start: 'Go. Elbows down to your sides.', position: [at('arm_raise', { min: 110 }, 'Kneel, with your arms up')], reps: { lateral: rep('arm_lower', 75, 82, 105) }, faults: [fault('leaning', 'Leaned back', 'Keep your body still, and let your arms do the work.', 'trunk_lean', { over: 25 }, { now: 'Body still' }), SHORT('arm_lower', 135, 'Pull your elbows all the way to your sides.')], more: { on_floor: true } },
  'pull-up': { views: SIDE_VIEW, camera: 'Phone at about chest height, 3 m away, side-on, with the bar and your feet in view.', dose: reps(2, 5, 90), start: 'Go. Pull your chest to the bar.', missed: 'Not high enough to count.', position: [at('arm_raise', { min: 130 }, 'Hang from the bar')], reps: { lateral: rep('elbow_bend', 50, 58, 75) }, faults: [fault('swinging', 'Body swung', 'Stay still. No swinging.', 'trunk_lean', { over: 28 }, { now: 'No swinging' }), SHORT('elbow_bend', 95, 'Pull a little higher, until your chin is over the bar.')] },
  'dead-hang': { views: SIDE_VIEW, camera: 'Phone at about chest height, 3 m away, side-on, with the bar and your feet in view.', start: 'Go. Hang tall.', position: [at('arm_raise', { min: 130 }, 'Hang from the bar')], faults: [held('bent-arms', 'Arms bending', 'Let your arms straighten.', 'elbow_bend', { over: 40 }), held('swinging', 'Body swinging', 'Stay still, and breathe.', 'trunk_lean', { over: 22 })] },
  'band-pull-apart': { views: FRONT_VIEW, camera: FACE, dose: reps(2, 12, 30), start: 'Go. Pull the band apart.', position: [at('hands_apart', { max: 1.7 }, 'Hold the band in front of your chest')], reps: { anterior: rep('hands_apart', 1.9, 2.1, 2.7) }, faults: [fault('uneven', 'One hand higher', 'Keep both hands at the same height.', 'hands_uneven', { over: 0.2 }), fault('uneven-right', 'One hand higher', 'Keep both hands at the same height.', 'hands_uneven', { under: -0.2 }), SHORT('hands_apart', 3)] },
  'band-face-pull': { views: SIDE_VIEW, camera: MID, dose: reps(2, 12, 45), start: 'Go. Pull to your face.', position: [at('elbow_bend', { max: 40 }, 'Reach your arms out in front')], reps: { lateral: rep('elbow_bend', 40, 48, 65) }, faults: [fault('elbows-low', 'Elbows dropped', 'Keep your elbows high.', 'arm_raise', { under: 45 }, { now: 'Elbows high' }), fault('leaning', 'Leaned back', 'Stand still, and let your arms do the work.', 'trunk_lean', { over: 18 }, { now: 'Stand still' }), SHORT('elbow_bend', 80)] },
  'chest-supported-row': { views: SIDE_VIEW, camera: 'Phone at about knee height, 2.5 m away, side-on.', dose: reps(2, 8, 60), start: 'Go. Elbows up and back.', missed: 'Not high enough to count. Pull your elbows up further.', position: [at('trunk_lean', { min: 25, max: 115 }, 'Lie with your chest on the bench'), at('elbow_up', { max: 0.3 }, 'Let your arms hang straight down')], reps: { lateral: rep('arm_pull', 0.45, 0.55, 0.75) }, faults: [fault('swinging', 'Chest left the bench', 'Keep your chest on the bench.', 'trunk_rise', { over: 12 }, { now: 'Chest down' }), SHORT('arm_pull', 0.85, 'Pull your elbows a little higher.', 'short-pull')], more: { loose_angle: true, on_floor: true } },
  'straight-arm-pulldown': { views: SIDE_VIEW, camera: MID, dose: reps(2, 10, 45), start: 'Go. Straight arms, down to your thighs.', position: [at('arm_raise', { min: 95 }, 'Hold the band with your arms up in front')], reps: { lateral: rep('arm_lower', 88, 95, 120) }, faults: [fault('bent-arms', 'Elbows bent', 'Keep your arms straight.', 'elbow_bend', { over: 40 }, { now: 'Arms straight' }), SHORT('arm_lower', 145, 'All the way down to your thighs.')] },
  'renegade-row': { views: SIDE_VIEW, camera: LOW.replace(' Lie side-on.', ' Turn side-on.'), start: 'Go. Row one side, then the other.', position: PLANK.slice(0, 1), faults: LINE(), more: { feet_optional: true } },
  'biceps-curl': { views: SIDE_VIEW, camera: MID, dose: reps(2, 10, 45), start: 'Go. Curl up.', position: [at('elbow_bend', { max: 45 }, 'Let your arms hang straight')], reps: { lateral: rep('elbow_bend', 50, 60, 85) }, faults: [fault('elbows-forward', 'Elbows moved forward', 'Keep your elbows by your sides.', 'arm_raise', { over: 40 }, { now: 'Elbows still' }), fault('swinging', 'Body swung', 'Stand still. Use less weight if you swing.', 'trunk_lean', { over: 16 }, { now: 'Stand still' }), SHORT('elbow_bend', 110, 'Curl all the way up.')] },
  'hammer-curl': { as: 'biceps-curl', dose: reps(2, 10, 45) },
  'triceps-extension': { views: SIDE_VIEW, camera: 'Phone at about chest height, 3 m away, side-on, with space above your head.', dose: reps(2, 10, 45), start: 'Go. Lower behind your head.', position: [at('arm_raise', { min: 130 }, 'Lift the weight overhead'), at('elbow_bend', { max: 45 }, 'Straighten your arms')], reps: { lateral: rep('elbow_bend', 50, 58, 75) }, faults: [fault('elbows-drift', 'Elbows dropped forward', 'Keep your elbows pointing up.', 'arm_raise', { under: 125 }, { now: 'Elbows up' }), SHORT('elbow_bend', 88)] },
  'lateral-raise': { views: FRONT_VIEW, camera: FACE, dose: reps(2, 10, 45), start: 'Go. Out to the sides.', position: [at('arms_out', { max: 30 }, 'Let your arms hang by your sides')], reps: { anterior: rep('arms_out', 35, 42, 58) }, faults: [fault('too-high', 'Hands above your shoulders', 'Stop when your hands are level with your shoulders.', 'arms_high', { over: 108 }, { now: 'Not so high' }), fault('left-behind', 'Left arm lower', 'Lift both arms to the same height. Your left was lower.', 'hands_uneven', { under: -0.2 }), fault('right-behind', 'Right arm lower', 'Lift both arms to the same height. Your right was lower.', 'hands_uneven', { over: 0.2 }), ...LEANS, SHORT('arms_out', 70, 'A little higher, up to your shoulders.')] },
  'clamshell': { views: FRONT_VIEW, camera: 'Phone between floor and knee height, about 2.5 m away. Lie facing it, with all of you in the picture.', dose: reps(2, 12, 20, true), start: 'Go. Open your top knee.', position: [at('side_lying', { min: 50 }, 'Lie on your side, facing the phone'), at('knees_apart', { max: 0.3 }, 'Put your knees together')], reps: { anterior: rep('knees_apart', 0.3, 0.34, 0.45) }, faults: [fault('feet-apart', 'Feet came apart', 'Keep your feet touching.', 'feet_apart', { over: 0.35 }, { now: 'Feet together' }), SHORT('knees_apart', 0.5, 'Open your knee a little further.')], more: { on_floor: true } },
  'side-leg-raise': { views: FRONT_VIEW, camera: 'Phone between floor and knee height, about 2.5 m away. Lie facing it, with all of you in the picture.', dose: reps(2, 10, 20, true), start: 'Go. Lift your top leg.', position: [at('side_lying', { min: 50 }, 'Lie on your side, facing the phone'), at('legs_apart', { max: 12 }, 'Put your legs together')], reps: { anterior: rep('legs_apart', 14, 16, 22) }, faults: [fault('too-high', 'Leg too high', 'Not so high. Keep your hips still.', 'legs_apart', { over: 52 }, { now: 'Not so high' }), SHORT('legs_apart', 27, 'Lift your leg a little higher.')], more: { on_floor: true } },
  'donkey-kick': { views: SIDE_VIEW, camera: LOW.replace(' Lie side-on.', ' Turn side-on, with your {side} leg nearest the phone.'), dose: reps(2, 10, 20, true), start: 'Go. Push your heel up.', position: [at('trunk_lean', { min: 60, max: 120 }, 'Get onto your hands and knees'), at('hip_open', { max: 25 }, 'Put your {side} knee under your hip')], reps: { lateral: rep('hip_open', 30, 36, 52) }, faults: [fault('too-high', 'Kicked too high', 'Not so high. Stop before your back arches.', 'hip_open', { over: 105 }, { now: 'Not so high' }), fault('straight-leg', 'Knee straightened', 'Keep your knee bent.', 'knee_bend', { under: 50 }, { now: 'Knee bent' }), SHORT('hip_open', 65, 'Push your foot a little higher.')], more: { on_floor: true, back: 'steady' } },
  'high-plank': { like: 'plank', start: 'Go. Push the floor away.' },
  'knee-plank': { views: SIDE_VIEW, camera: LOW.replace(' Lie side-on.', ' Turn side-on.'), start: 'Go. Hold it there.', position: [at('trunk_lean', { min: 50, max: 125 }, 'Get onto your forearms and knees'), at('elbow_drop', { min: 0.3 }, 'Lift up onto your forearms')], faults: LINE('hip_sag_knees'), more: { feet_optional: true } },
  'shoulder-tap': { views: SIDE_VIEW, camera: LOW.replace(' Lie side-on.', ' Turn side-on.'), start: 'Go. Tap, down, and change.', position: PLANK.slice(0, 1), faults: LINE(), more: { feet_optional: true } },
  'slow-mountain-climber': { views: SIDE_VIEW, camera: LOW.replace(' Lie side-on.', ' Turn side-on.'), start: 'Go. One knee in, and back.', position: PLANK, faults: TRUNK_LINE, more: { feet_optional: true } },
  'hollow-hold': { views: SIDE_VIEW, camera: LOW, start: 'Go. Lower back down, and hold.', position: [at('trunk_lean', { min: 50, max: 100 }, 'Lie on your back and lift your shoulders'), at('hip_bend', { min: 12 }, 'Lift your legs and shoulders')], faults: [held('legs-high', 'Legs too high', 'Lower your legs a little, if your back stays down.', 'hip_bend', { over: 75 }), held('knees-bent', 'Knees bending', 'Straighten your legs, if your back stays down.', 'knee_bend', { over: 45 })], more: { back: 'none' } },
  'reverse-crunch': { views: SIDE_VIEW, camera: LOW, dose: reps(2, 10, 45), start: 'Go. Curl your knees to your chest.', position: [at('trunk_lean', { min: 65, max: 120 }, 'Lie on your back'), at('hip_bend', { min: 50, max: 104 }, 'Put your knees over your hips')], reps: { lateral: rep('hip_close', 15, 18, 28) }, faults: [fault('legs-swing', 'Legs straightened', 'Keep your knees bent, and don\'t swing.', 'knee_bend', { under: 45 }, { now: 'Knees bent' }), SHORT('hip_close', 32, 'Curl a little further, until your hips lift.')], more: { on_floor: true, back: 'none' } },
  'bear-hold': { views: SIDE_VIEW, camera: LOW.replace(' Lie side-on.', ' Turn side-on.'), start: 'Go. Knees just off the floor.', position: [at('trunk_lean', { min: 60, max: 120 }, 'Get onto your hands and toes'), at('hip_bend', { min: 50 }, 'Keep your knees under your hips')], faults: [held('hips-high', 'Hips too high', 'Lower your hips, so your back is level.', 'hips_up', { over: 0.3 }), held('back-rounding', 'Back rounded as you held', 'Flatten your back a little.', 'back_change', { over: 14 })] },
  'pallof-press': { views: SIDE_VIEW, camera: MID, dose: reps(2, 8, 30, true), start: 'Go. Press straight out.', position: [at('reach', { max: 0.65 }, 'Hold the band at your chest')], reps: { lateral: rep('reach', 0.68, 0.72, 0.85) }, faults: [fault('leaning', 'Leaned', 'Stand tall, with your ribs down.', 'trunk_lean', { over: 16 }, { now: 'Stand tall' }), fault('hands-low', 'Hands dropped', 'Press straight out from your chest.', 'arm_raise', { under: 50 }), SHORT('reach', 0.9, 'Press out until your arms are straight.')] },
  'scapular-push-up': { views: SIDE_VIEW, camera: LOW.replace(' Lie side-on.', ' Turn side-on.'), start: 'Go. Sink, and push away.', position: PLANK, faults: [held('bent-arms', 'Elbows bent', 'Keep your elbows straight. Only your shoulder blades move.', 'elbow_bend', { over: 32 }), held('hips-low', 'Hips dropped', 'Lift your hips a little.', 'hips_up', { under: -0.75 })], more: { feet_optional: true, back: 'none' } },
  'inchworm': { views: SIDE_VIEW, camera: 'Phone at about knee height, 3 m away, side-on. Start at one edge of the picture, so there is room to walk your hands out.', dose: reps(1, 5, 20), start: 'Go. Fold, and walk your hands out slowly.', missed: 'Not far enough to count. Walk out to a plank.', position: [at('trunk_lean', { max: 25 }, 'Stand up tall')], reps: { lateral: rep('hands_out', 1, 1.2, 2) },
    faults: [fault('hips-low', 'Hips dropped in the plank', 'Keep your hips in line in the plank. They dropped.', 'plank_sag', { over: 14 }, { during: 'peak' }), fault('hips-high', 'Plank not flat', 'Walk out until your body is one straight line.', 'plank_sag', { under: -25 }), fault('too-fast', 'Walked too fast', 'Slower. Small steps with your hands.', 'hands_speed', { over: 1.5 }, { during: 'peak' }), SHORT('hands_out', 2.2, 'Walk your hands out a little further.')], more: { loose_angle: true, on_floor: true } },
  'deep-squat-hold': { views: SIDE_VIEW, camera: 'Phone at knee height, about 2.5 m away, side-on.', start: 'Go. Sit low, and breathe.', position: [at('knee_bend', { min: 80 }, 'Squat down as low as you can')], faults: [held('heels-up', 'Heels came up', 'Put your heels down. Sit a little higher if you need to.', 'heel_rise', { over: 'heel_rise_mild' }), held('chest-down', 'Chest dropped forward', 'Lift your chest.', 'trunk_lean', { over: 50 })] },
  'hip-switch': { views: FRONT_VIEW, camera: 'Phone at about knee height, 2.5 m away. Sit facing it, with all of you in the picture.', dose: reps(1, 10, 20), start: 'Go. Knees to one side, then the other.', position: [at('knees_over', { max: 0.25 }, 'Sit with your knees up and your feet wide')], reps: { anterior: rep('knees_over', 0.25, 0.28, 0.4) }, faults: [fault('leaning', 'Leaned to one side', 'Sit tall. Only your legs move.', 'tilt', { over: 16 }, { now: 'Sit tall' }), SHORT('knees_over', 0.45, 'A little further, if your knees are comfortable.')], more: { on_floor: true } },
  'rock-back': { views: SIDE_VIEW, camera: LOW.replace(' Lie side-on.', ' Turn side-on.'), dose: reps(1, 8, 20), start: 'Go. Hips back towards your heels.', position: [at('trunk_lean', { min: 60, max: 120 }, 'Get onto your hands and knees'), at('hip_bend', { max: 98 }, 'Put your hips over your knees')], reps: { lateral: rep('hip_close', 12, 15, 20) }, faults: [fault('chest-up', 'Chest lifted', 'Keep your back level as your hips go back.', 'trunk_lean', { under: 55 }, { now: 'Back level' }), SHORT('hip_close', 23, 'Push your hips back a little further, if your back stays flat.')], more: { on_floor: true } },
  'jumping-jack': { views: FRONT_VIEW, camera: HIGH, dose: reps(1, 20, 20), start: 'Go. Out and in.', position: [at('arms_out', { max: 40 }, 'Stand with your arms by your sides')], reps: { anterior: rep('arms_out', 60, 75, 110) }, faults: [SHORT('arms_out', 130, 'Swing your arms all the way up.')] },
  'side-reach': { views: FRONT_VIEW, camera: HIGH, dose: reps(1, 8, 15), start: 'Go. Reach over, and change sides.', position: [at('tilt', { max: 6 }, 'Stand up tall')], reps: { anterior: rep('tilt', 6, 7, 10) }, faults: [SHORT('tilt', 12, 'Reach over a little further, if it\'s comfortable.')] },
};
CAMERA['chin-up'] = { ...CAMERA['pull-up'], start: 'Go. Chin over the bar.' };
CAMERA['alternating-reverse-lunge'] = { ...TURNS, start: 'Go. Step back, down, and stand. Change legs.' };
CAMERA['alternating-forward-lunge'] = { ...TURNS, start: 'Go. Step forward, down, and push back. Change legs.' };

SHOW['alternating-reverse-lunge'] = { demo: alternating(7.5, REVERSE) };
SHOW['alternating-forward-lunge'] = { demo: alternating(7.5, FORWARD) };
Object.assign(SHOW, {
  'goblet-sumo-squat': { demo: wideSquat(CLASP, { hold: goblet }) },
  'back-sumo-squat': { demo: wideSquat(ON_BACK, { hold: one('barbell', 'back') }), weight: BACK },
  'front-sumo-squat': { demo: wideSquat(RACKED, { hold: one('barbell', 'rack') }), weight: RACK },
  'goblet-split-squat': { demo: split({ arms: [20, 150] }), wide: { nearArm: [16, 17, 5], farArm: [-16, -17, -5] }, hold: goblet },
  'same-side-split-squat': { demo: split(), wide: {}, hold: one('dumbbell', 'near') }, 'opposite-side-split-squat': { demo: split(), wide: {}, hold: one('dumbbell', 'far') },
  'same-side-staggered-deadlift': { wide: {}, hold: one('kettlebell', 'near') }, 'opposite-side-staggered-deadlift': { wide: {}, hold: one('kettlebell', 'far') },
  'dumbbell-single-leg-deadlift': { demo: ONE_LEG, wide: {}, hold: both('dumbbell') }, 'same-side-single-leg-deadlift': { demo: ONE_LEG, wide: {}, hold: one('kettlebell', 'near') }, 'opposite-side-single-leg-deadlift': { demo: ONE_LEG, wide: {}, hold: one('kettlebell', 'far') },
  'barbell-glute-bridge': { hold: one('barbell', 'hips'), weight: HIPS }, 'barbell-hip-thrust': { hold: one('barbell', 'hips'), weight: HIPS },
});
