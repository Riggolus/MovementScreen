/**
 * scenes.js
 * Looping demos drawn as an animated figure: one per movement and camera view,
 * plus the tutorial's setup scenes.
 *
 * A scene is { duration, still, label, draw(t) }. draw() returns the SVG for
 * that moment, `still` is the most useful single frame, and units are roughly
 * centimetres with the floor at y = 0 and up negative.
 */
import { GAIT_ENABLED } from '../features.js';
import { drawAthlete } from './athlete.js';
import { boxFrom, turned, weightSpot, widthsOf } from './turn.js';

const LIMB = { shin: 42, thigh: 43, torso: 50, upperArm: 29, forearm: 25 };
const ANKLE_Y = -6;
const STAND_HIP_Y = ANKLE_Y - LIMB.shin - LIMB.thigh + 0.5;

const rad = d => (d * Math.PI) / 180;
const mix = (a, b, k) => a + (b - a) * k;
const mix2 = (p, q, k) => [mix(p[0], q[0], k), mix(p[1], q[1], k)];
export const ease = k => (1 - Math.cos(Math.PI * Math.min(1, Math.max(0, k)))) / 2;
/** Point `len` from p; 0 degrees is straight down, 90 is to the right. */
const from = (p, len, deg) => [p[0] + len * Math.sin(rad(deg)), p[1] + len * Math.cos(rad(deg))];

/** Middle joint of a two-part limb. `bend` picks which way it points. */
function middleJoint(a, b, lenA, lenB, bend) {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const d = Math.min(Math.hypot(dx, dy), lenA + lenB - 0.01);
  const along = (lenA * lenA - lenB * lenB + d * d) / (2 * d);
  const off = Math.sqrt(Math.max(0, lenA * lenA - along * along)) * bend;
  const ux = dx / Math.hypot(dx, dy), uy = dy / Math.hypot(dx, dy);
  return [a[0] + ux * along + uy * off, a[1] + uy * along - ux * off];
}

// ── Drawing ───────────────────────────────────────────────
const n = v => v.toFixed(1);
const line = (points, cls) => `<polyline class="${cls}" points="${points.map(p => `${n(p[0])},${n(p[1])}`).join(' ')}"/>`;
const text = (x, y, s, cls = '') => `<text class="d-text ${cls}" x="${x}" y="${y}">${s}</text>`;
const floor = (a = -105, b = 105) => line([[a, 3], [b, 3]], 'd-floor');
const group = (transform, body) => `<g transform="${transform}">${body}</g>`;

const drawPose = drawAthlete;

/** A scene of one person. `pose` is their position at a time, and `around` puts the drawing in its place. */
const posed = scene => ({ ...scene, draw: t => scene.around(drawPose(scene.pose(t))) });
/** The same scene with one joint's angle drawn on. */
export const marked = (scene, joint) => ({ ...scene, draw: t => scene.around(drawPose(scene.pose(t), joint)) });

// ── Poses, side view, facing right. k: 0 = start, 1 = end position ──
function sideLeg(hip, ankle, footAngle = 0) {
  const toe = [ankle[0] + 15 * Math.cos(rad(footAngle)), ankle[1] + 5 + 15 * Math.sin(rad(footAngle))];
  return [hip, middleJoint(hip, ankle, LIMB.thigh, LIMB.shin, 1), ankle, toe];
}

function sideBody(hip, lean, armDeg, elbowBend = 12, farArmDeg = armDeg) {
  const shoulder = [hip[0] + LIMB.torso * Math.sin(rad(lean)), hip[1] - LIMB.torso * Math.cos(rad(lean))];
  const arm = deg => {
    const elbow = from(shoulder, LIMB.upperArm, deg);
    return [shoulder, elbow, from(elbow, LIMB.forearm, deg + elbowBend)];
  };
  const neck = lean * 0.6;
  return {
    trunk: [hip, shoulder],
    head: [shoulder[0] + 20 * Math.sin(rad(neck)), shoulder[1] - 20 * Math.cos(rad(neck))],
    nearArm: arm(armDeg),
    farArm: arm(farArmDeg),
  };
}

export function squatSide(k) {
  const hip = [mix(0, -29, k), mix(STAND_HIP_Y, -49, k)];
  const leg = sideLeg(hip, [0, ANKLE_Y]);
  return { ...sideBody(hip, mix(2, 34, k), mix(4, 82, k), mix(10, 4, k)), nearLeg: leg, farLeg: leg };
}

export function lungeSide(k, nearLeads) {
  const hip = [mix(-9, -6, k), mix(-79, -50, k)];
  const front = sideLeg(hip, [30, ANKLE_Y]);
  // Back foot stays on its toes, so its heel is up
  const rearAnkle = [-50, -17];
  const rear = [hip, middleJoint(hip, rearAnkle, LIMB.thigh, LIMB.shin, 1), rearAnkle, [-41, -2]];
  return { ...sideBody(hip, 3, 6, 12), nearLeg: nearLeads ? front : rear, farLeg: nearLeads ? rear : front };
}

export function overheadSide(k) {
  const hip = [0, STAND_HIP_Y];
  const leg = sideLeg(hip, [0, ANKLE_Y]);
  return { ...sideBody(hip, 1, mix(4, 177, k), mix(10, 2, k)), nearLeg: leg, farLeg: leg };
}

export function hingeSide(k) {
  const hip = [mix(0, -20, k), mix(STAND_HIP_Y, -84, k)];
  const leg = sideLeg(hip, [0, ANKLE_Y]);
  return { ...sideBody(hip, mix(2, 72, k), mix(4, -4, k), mix(10, 4, k)), nearLeg: leg, farLeg: leg };
}

export function plankSide() {
  const ankle = [-81, -11], shoulder = [52, -34];
  const leg = [mix2(ankle, shoulder, 0.63), mix2(ankle, shoulder, 0.31), ankle, [-77, 0]];
  const arm = [shoulder, [54, -5], [78, -3]];
  return { trunk: [leg[0], shoulder], head: [shoulder[0] + 19, shoulder[1] - 6], nearArm: arm, farArm: arm, nearLeg: leg, farLeg: leg };
}

/** k: 0 = back sunk down (cow), 1 = back rounded up (cat) */
export function catCowSide(k) {
  const hip = [-26, -46], shoulder = [24, -54], bow = mix(16, -30, k);
  const middle = [mix(hip[0], shoulder[0], 0.5), mix(hip[1], shoulder[1], 0.5) + bow];
  const trunk = Array.from({ length: 13 }, (_, i) => mix2(mix2(hip, middle, i / 12), mix2(middle, shoulder, i / 12), i / 12));
  const leg = [hip, [-28, -3], [-69, -4], [-80, 0]], arm = [shoulder, [25, -26], [24, 0]];
  return { trunk, head: [mix(43, 38, k), mix(-65, -40, k)], nearArm: arm, farArm: arm, nearLeg: leg, farLeg: leg };
}

const STEP = 25; // how far each foot lands in front of the hips
export const GAIT = { cycle: 1.25, stance: 0.6, travel: (2 * STEP) / 0.6 };

export function gaitSide(phase, x) {
  // Highest over a straight standing leg, lowest when both feet are down
  const hip = [x, -88 + 2 * Math.cos(4 * Math.PI * (phase - 0.05))];
  const leg = p => {
    p = ((p % 1) + 1) % 1;
    if (p < GAIT.stance) {
      const k = p / GAIT.stance;
      const heelUp = Math.max(0, (k - 0.7) / 0.3);
      return sideLeg(hip, [x + mix(STEP, -STEP, k), ANKLE_Y - 7 * heelUp], mix(-12 * Math.max(0, 1 - k * 6), 30, heelUp));
    }
    const k = (p - GAIT.stance) / (1 - GAIT.stance);
    return sideLeg(hip, [x + mix(-STEP, STEP, ease(k)), ANKLE_Y - 7 * (1 - k) - 9 * Math.sin(Math.PI * k)], mix(30, -12, k));
  };
  const swing = 24 * Math.cos(2 * Math.PI * phase);
  return { ...sideBody(hip, 4, -swing, 22, swing), nearLeg: leg(phase), farLeg: leg(phase + 0.5) };
}

// ── Poses, front view. Depth is foreshortened, so points are placed directly ──
function frontBody(hipY, trunkLength, arm) {
  const y = hipY - trunkLength;
  const armOn = s => [[s * 17, y], ...arm(s, [s * 17, y])];
  return {
    trunk: [[0, hipY], [0, y]],
    head: [0, y - 19],
    nearArm: [...armOn(-1).reverse(), ...armOn(1)],
    farArm: [],
  };
}
const frontLegs = (left, right) => ({ nearLeg: [...left].reverse().concat(right), farLeg: [] });

export function squatFront(k) {
  const hipY = mix(STAND_HIP_Y, -47, k);
  const leg = s => [[s * 10, hipY], [s * mix(13, 30, k), mix(-48, -45, k)], [s * 17, ANKLE_Y], [s * 24, -1]];
  const arm = (s, sh) => [
    [sh[0] + s * mix(4, 3, k), sh[1] + mix(28.5, 5, k)],
    [sh[0] + s * mix(6, -3, k), sh[1] + mix(53, 7, k)],
  ];
  return { ...frontBody(hipY, mix(50, 41, k), arm), ...frontLegs(leg(-1), leg(1)) };
}

/** A squat with a weight held at the chest. */
export function gobletSide(k) {
  const p = squatSide(k), [x, y] = p.trunk[1], wrist = [x + 17, y + 15];
  const arm = [[x, y], middleJoint([x, y], wrist, LIMB.upperArm, LIMB.forearm, -1), wrist];
  return { ...p, nearArm: arm, farArm: arm, bell: [wrist[0] + 5, wrist[1] + 5] };
}
export function gobletFront(k) {
  const hipY = mix(STAND_HIP_Y, -47, k), arm = (s, sh) => [[sh[0] + s * 3, sh[1] + 25], [sh[0] - s * 11, sh[1] + 12]];
  const body = frontBody(hipY, mix(50, 44, k), arm);
  return { ...squatFront(k), ...body, bell: [0, body.nearArm[0][1] + 6] };
}

/** `lead` is +1 when the leg on the right of the picture is in front. */
export function lungeFront(k, lead) {
  const hipY = mix(-80, -50, k);
  const front = [[lead * 9, hipY], [lead * 13, mix(-46, -47, k)], [lead * 13, ANKLE_Y + 2], [lead * 17, 0]];
  const rear  = [[-lead * 9, hipY], [-lead * 13, mix(-42, -9, k)], [-lead * 13, -16], [-lead * 13, -4]];
  const arm = (s, sh) => [[sh[0] + s * 4, sh[1] + 28.5], [sh[0] + s * 6, sh[1] + 53]];
  return { ...frontBody(hipY, 50, arm), nearLeg: [[0, hipY], ...front], farLeg: [[0, hipY], ...rear] };
}

export function overheadFront(k) {
  const leg = s => [[s * 10, STAND_HIP_Y], [s * 11.5, -48], [s * 13, ANKLE_Y], [s * 19, -1]];
  const arm = (s, sh) => {
    const p = from([0, 0], LIMB.upperArm, mix(8, 174, k)), q = from(p, LIMB.forearm, mix(5, 178, k));
    return [[sh[0] + s * p[0], sh[1] + p[1]], [sh[0] + s * q[0], sh[1] + q[1]]];
  };
  return { ...frontBody(STAND_HIP_Y, 50, arm), ...frontLegs(leg(-1), leg(1)) };
}

// ── Movement scenes ───────────────────────────────────────
const REP = 3.6;
/** One slow rep: 0 up, 1 at the end position. */
function rep(t) {
  t %= REP;
  if (t < 0.4) return 0;
  if (t < 1.7) return ease((t - 0.4) / 1.3);
  if (t < 2.1) return 1;
  return 1 - ease((t - 2.1) / 1.2);
}
const REP_BOTTOM = 1.9;

const NAME = { squat: 'squat', lunge: 'split squat', overhead: 'overhead reach', gait: 'walk', hinge: 'hip hinge', plank: 'plank', catcow: 'cat-cow', baseline: 'spine baseline', body: 'body scan' };
const opposite = side => (side === 'left' ? 'right' : 'left');

/** Someone with their left side to the camera faces the left of the picture. */
const facing = (nearSide, body) => (nearSide === 'left' ? group('scale(-1 1)', body) : body);

function repScene(screen, view, nearSide, leadSide) {
  const front = view === 'anterior';
  const pose = {
    squat:    front ? squatFront : squatSide,
    goblet:   front ? gobletFront : gobletSide,
    lunge:    front ? k => lungeFront(k, leadSide === 'left' ? 1 : -1) : k => lungeSide(k, leadSide === nearSide),
    overhead: front ? overheadFront : overheadSide,
  }[screen];
  const label = front ? 'Face the camera' : `${nearSide === 'left' ? 'Left' : 'Right'} side to the camera`;
  return posed({
    duration: REP,
    still: REP_BOTTOM,
    label: () => (screen === 'lunge' ? `${label}, ${leadSide} foot forward` : label),
    pose: t => pose(rep(t)),
    around: body => floor() + (front ? body : facing(nearSide, body)),
  });
}

const onFloor = body => floor() + body;
const FLOOR_SCENES = {
  body: posed({ duration: 4, still: 2, label: () => 'Face the camera, arms slightly out', pose: () => overheadFront(0), around: onFloor }),
  baseline: posed({ duration: REP, still: REP_BOTTOM, label: () => 'Side-on: stand, then bend', pose: t => hingeSide(rep(t)), around: onFloor }),
  hinge:  posed({ duration: REP, still: REP_BOTTOM, label: () => 'Bend at your hips, back flat', pose: t => hingeSide(rep(t)), around: onFloor }),
  plank:  posed({ duration: 4, still: 2, label: () => 'Hold one straight line', pose: () => plankSide(), around: onFloor }),
  catcow: posed({ duration: REP * 1.4, still: REP_BOTTOM * 1.4, label: t => (rep(t / 1.4) > 0.5 ? 'Round your back up' : 'Let your back sink'), pose: t => catCowSide(rep(t / 1.4)), around: onFloor }),
};

function gaitScene(nearSide) {
  const cycles = 4;
  const duration = GAIT.cycle * cycles;
  const width = GAIT.travel * cycles;
  return {
    duration,
    still: duration / 2 + 0.05,
    label: () => `Walk past the camera, ${nearSide} side nearest`,
    draw: t => {
      const phase = t / GAIT.cycle;
      return floor() + facing(nearSide, drawPose(gaitSide(phase, -width / 2 + GAIT.travel * phase)));
    },
  };
}

/** Play scenes one after another as a single loop. */
function sequence(scenes, still = scenes[0].still) {
  const at = t => {
    for (const s of scenes) {
      if (t < s.duration) return [s, t];
      t -= s.duration;
    }
    return [scenes.at(-1), scenes.at(-1).duration - 0.001];
  };
  return {
    duration: scenes.reduce((sum, s) => sum + s.duration, 0),
    still,
    label: t => { const [s, local] = at(t); return s.label(local); },
    draw: t => { const [s, local] = at(t); return s.draw(local); },
  };
}

const titled = (title, scene) => ({ ...scene, label: () => title });

/** Demo for the movement, camera view and side chosen on the home screen. */
export function movementScene(screen, { view = 'anterior', nearSide = 'left', leadSide = 'left' } = {}) {
  if (FLOOR_SCENES[screen]) return FLOOR_SCENES[screen];
  if (screen === 'gait') return gaitScene(nearSide);
  if (view !== '3d') return repScene(screen, view, nearSide, leadSide);
  // Same order as the multi-view recording
  return sequence([['anterior', null], ['lateral', 'right'], ['lateral', 'left']].map(([v, near], i) => {
    const s = repScene(screen, v, near, leadSide);
    return { ...s, label: t => `${i + 1} of 3: ${s.label(t).toLowerCase()}` };
  }));
}

/** A demo made from poses in an exercise file, drawn facing right: back and forth between two, or round and round. */
export function poseScene({ poses, seconds, props = [], wide = null, hold = [], above = false }, nearSide = 'right', view = 'lateral') {
  if (above) { // looking down on someone who is lying on a mat
    const flat = poseScene({ poses, seconds });
    return posed({ ...flat, label: () => 'Seen from above', pose: t => ({ ...flat.pose(t), above }), around: body => '<rect class="d-mat" x="-70" y="-184" width="140" height="176" rx="10"/><rect class="d-pillow" x="-38" y="-174" width="66" height="36" rx="12"/>' + facing(nearSide, body) });
  }
  if (wide || hold.length) return solidScene({ poses, seconds, props, wide: wide ?? {}, hold }, nearSide, view);
  const around = body => floor() + facing(nearSide, props.map(points => line(points, 'd-prop')).join('') + body); // props: a chair, bench, bar or wall
  const between = (a, b, k) => Object.fromEntries(['trunk', 'nearArm', 'farArm', 'nearLeg', 'farLeg'].map(l => [l, a[l].map((p, i) => mix2(p, b[l][i], k))]).concat([['head', mix2(a.head, b.head, k)]]));
  if (poses.length > 2) {
    const at = t => { const p = (t / seconds) * poses.length, i = Math.floor(p) % poses.length; return between(poses[i], poses[(i + 1) % poses.length], p % 1); };
    return posed({ duration: seconds, still: seconds / poses.length, label: () => '', pose: at, around });
  }
  const slow = seconds / REP;
  return posed({ duration: seconds, still: REP_BOTTOM * slow, label: () => '', pose: t => between(poses[0], poses[1], rep(t / slow)), around });
}

const SIDES = ['trunk', 'nearArm', 'farArm', 'nearLeg', 'farLeg'];
/** The same for poses that can be seen from any side. Props are drawn from the side, so other views leave them out unless they have a width. */
function solidScene({ poses, seconds, props, wide, hold }, nearSide, view) {
  const flat = poseScene({ poses, seconds }), widths = poses.map((_, i) => widthsOf(Array.isArray(wide) ? wide[i] : wide)), last = poses.length - 1;
  // How wide each joint is changes in step with the pose
  const shape = { poses: poses.map((p, i) => ({ ...p, ...Object.fromEntries(SIDES.slice(1).map(l => [l, widths[i][l].map(z => [z, 0])])) })), seconds };
  const z = last ? poseScene(shape).pose : () => shape.poses[0];
  const pose = t => turned(flat.pose(t), Object.fromEntries(SIDES.slice(1).map(l => [l, z(t)[l].map(q => q[0])])), view, hold);
  const behind = props.filter(p => view === 'lateral' || p.length === 4).flatMap(p => (view === 'lateral' ? [p] : boxFrom(p, view))).map(points => line(points, 'd-prop')).join('');
  return posed({ duration: seconds, still: flat.still, label: () => '', pose, around: body => floor() + facing(nearSide, behind + body) });
}

/** The ways a demo can be looked at. Empty when there's only one. */
export const viewsOf = ({ demo, views = [] }) => (demo.wide ? ['anterior', 'lateral', 'angle'] : demo.scene && views.length > 1 ? views : []);
/** The one to begin with: how the camera sees it, or else from the side. */
export const firstView = ({ demo, views }) => views?.[0] ?? (demo.wide ? 'lateral' : null);

/** A close-up of where the weight goes, as two stills. @returns {string[]} SVGs, or none without a weight that rests on the body */
export function placementOf(demo) {
  const w = demo.hold?.find(h => ['back', 'rack', 'hips'].includes(h.at));
  if (!w) return [];
  const pose = demo.poses.reduce((a, b) => (b.head[1] < a.head[1] ? b : a)), wide = Array.isArray(demo.wide) ? demo.wide[demo.poses.indexOf(pose)] : demo.wide ?? {};
  return ({ back: ['lateral', 'behind'], rack: ['lateral', 'anterior'], hips: ['lateral'] })[w.at].map(view => {
    const [x, y] = weightSpot(pose, wide, view, w), size = view === 'lateral' ? 84 : 150;
    return `<svg viewBox="${n(x - size / 2)} ${n(y - size * 0.42)} ${size} ${n(size * 0.72)}" aria-hidden="true">${drawPose(turned(pose, wide, view, demo.hold))}</svg>`;
  });
}

/** The same scene in a mirror, to match the picture from a front camera. Words stay readable. */
export const mirrored = scene => {
  const turn = body => group('scale(-1 1)', body);
  return scene.pose ? posed({ ...scene, around: body => turn(scene.around(body)) }) : { ...scene, draw: t => turn(scene.draw(t)) };
};

/**
 * The demo of an exercise file, turned the way the person will look on screen.
 * side: the side nearest the camera, or the working side when they face it. mirror: true for a front camera
 */
export function exerciseScene(demo, { view = null, side = null, mirror = false } = {}) {
  const near = side ?? 'left';
  let scene;
  // Someone facing you and lying on their left side has their head on your right
  if (demo.poses && (demo.wide || demo.hold)) scene = poseScene(demo, near, view ?? 'lateral');
  else if (demo.poses) scene = poseScene(demo, view === 'anterior' ? opposite(near) : near);
  // The scenes on the floor are only drawn with the right side nearest
  else if (FLOOR_SCENES[demo.scene]) scene = near === 'left' ? mirrored(FLOOR_SCENES[demo.scene]) : FLOOR_SCENES[demo.scene];
  else scene = movementScene(demo.scene, { view: view ?? undefined, nearSide: near, leadSide: near });
  return mirror ? mirrored(scene) : scene;
}

export const describe = screen => `Animated demo of a ${NAME[screen]}`;

// ── Tutorial scenes ───────────────────────────────────────
const phone = (x, y) => `<g transform="translate(${x} ${y})"><path class="d-stand" d="M0 12V${-y + 2}M-9 ${-y + 2}H9"/><rect class="d-phone" x="-5" y="-14" width="10" height="28" rx="2.5"/></g>`;

const placePhone = {
  duration: 5,
  still: 3.5,
  label: () => 'Phone at hip height, about 2 m away',
  draw: t => {
    const drop = ease(t / 0.9), show = ease((t - 0.9) / 0.9), fade = 1 - ease((t - 4.6) / 0.4);
    const [x0, x1] = [-74, 58];
    return `<g opacity="${n(fade)}">${floor()}
      ${group(`translate(66 0)`, drawPose(overheadFront(0)))}
      <g opacity="${drop.toFixed(2)}" transform="translate(0 ${n(-26 * (1 - drop))})">${phone(-82, -90)}</g>
      <g opacity="${show.toFixed(2)}">
        <path class="d-guide" d="M${x0} -90H${n(mix(x0, x1 - 18, show))}"/>
        ${text(-24, -98, 'Hip height')}
        <path class="d-arrow" d="M-78 18H54M-72 13l-6 5 6 5M48 13l6 5-6 5"/>
        ${text(-12, 33, 'About 2 m (6–8 ft)')}
      </g></g>`;
  },
};

const stepBack = {
  duration: 5,
  still: 4,
  label: t => (t > 2.6 ? 'Whole body in view' : 'Step back until you fit'),
  draw: t => {
    const back = ease((t - 0.7) / 1.8), fits = t > 2.6, fade = 1 - ease((t - 4.6) / 0.4);
    const size = mix(1.75, 0.92, back);
    return `<g opacity="${n(fade)}"><clipPath id="d-frame"><rect x="-52" y="-172" width="104" height="184" rx="10"/></clipPath>
      <rect class="d-screen" x="-52" y="-172" width="104" height="184" rx="10"/>
      <g clip-path="url(#d-frame)">${group(`translate(0 ${n(mix(66, -4, back))}) scale(${size.toFixed(3)})`, drawPose(overheadFront(0)))}</g>
      <path class="d-corners ${fits ? 'd-good' : ''}" d="M-44 -146V-164H-26M26 -164H44V-146M44 -14V4H26M-26 4H-44V-14"/>
      ${fits ? '<circle class="d-tick-bg" cx="52" cy="-172" r="12"/><path class="d-tick" d="m46.5 -172 4 4.5 7-8.5"/>' : ''}</g>`;
  },
};

const allMovements = sequence([
  titled('Squat',          repScene('squat', 'lateral', 'right', 'right')),
  titled('Split squat',    repScene('lunge', 'lateral', 'right', 'right')),
  titled('Overhead reach', repScene('overhead', 'anterior', null, null)),
  ...(GAIT_ENABLED ? [titled('Walk', gaitScene('right'))] : []),
]);

export const TUTORIAL_SCENES = { placePhone, stepBack, allMovements };
