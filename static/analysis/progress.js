/**
 * progress.js
 * Change over time. A recording is only ever compared with earlier recordings
 * of the same test: same movement, camera view, side and lead leg.
 */
import { formatMeasurement } from './ratings.js';
import { SHALLOW } from './depth.js';
import { shownPercent } from '../spine/baseline.js';

const SCREEN = { squat: 'Squat', lunge: 'Split squat', overhead: 'Overhead reach', gait: 'Walk', hinge: 'Hip hinge', plank: 'Plank', catcow: 'Cat-cow' };
const sideOf = a => a.near_side ?? a.views?.[0]?.near_side ?? null;

// These measure the back or the whole body, so it doesn't matter which side is filmed
const EITHER_SIDE = ['hinge', 'plank', 'catcow'];

/** Recordings with the same key can be compared. */
export function testKey(a) {
  const side = a.camera_angle === 'lateral' && !EITHER_SIDE.includes(a.screen_type) ? sideOf(a) ?? 'unknown' : '';
  return [a.screen_type, a.camera_angle, side, a.lead_side ?? ''].join('|');
}

/** "Split squat, left side view, right foot forward" */
export function testLabel(a) {
  if (EITHER_SIDE.includes(a.screen_type)) return SCREEN[a.screen_type];
  const side = sideOf(a);
  const view = a.camera_angle === 'anterior' ? 'front view'
    : a.camera_angle === '3d' ? 'multi-view'
    : side ? `${side} side view` : 'side view (side not recorded)';
  return [SCREEN[a.screen_type] ?? a.screen_type, view, a.lead_side && `${a.lead_side} foot forward`].filter(Boolean).join(', ');
}

/** @returns {{key, label, screen, sessions}[]} newest first, both tests and sessions */
export function groupByTest(assessments) {
  const groups = new Map();
  for (const a of [...assessments].sort((x, y) => new Date(y.recorded_at) - new Date(x.recorded_at))) {
    const key = testKey(a);
    if (!groups.has(key)) groups.set(key, { key, label: testLabel(a), screen: a.screen_type, sessions: [] });
    groups.get(key).sessions.push(a);
  }
  return [...groups.values()];
}

/** The latest usable recording of each test. */
export const latestPerTest = assessments => groupByTest(assessments.filter(a => a.worst_severity !== 'not_assessable'))
  .map(g => g.sessions[0]);

// ── Measurements ──────────────────────────────────────────
const HIP = 'knee medial deviation (normalized)', DEG = '(deg)', HEEL = 'heel rise (tibia-normalised)';
const BOTH = ['squat', 'lunge'], REPS = ['squat', 'lunge', 'overhead'], UPRIGHT = ['lunge'];
const pair = (key, label, rest) => ['left', 'right'].map(side => ({
  key: key(side), side, label: label(side === 'left' ? 'Left' : 'Right'), ...rest,
}));
const suffixed = base => side => `${base}${side === 'left' ? 'Left' : 'Right'}`;

// Two sets by one person, minutes apart and with equal effort, differed by 19 degrees
const CATCOW_MARGIN = 20;

/**
 * `margin` is how much a value can move between recordings from tracking noise
 * alone, so smaller changes count as the same. These are estimates.
 * Experimental ones have no limit. `more: true` means a higher value is better;
 * without it a change is only reported as a change. `own: true` takes the limit
 * from the recording, because it depends on the person, and always shows the change.
 */
const MEASURES = [
  ...pair(s => `${s}KneeFrontalAngle`, s => `${s} knee caving in`, { view: 'anterior', screens: BOTH, cutoff: 'knee_valgus', unit: HIP, margin: 0.03 }),
  { key: 'hipLateralShift', label: 'Hips shifting sideways', view: 'anterior', screens: BOTH, cutoff: 'hip_shift', unit: HIP, margin: 0.04, signed: true },
  { key: 'pelvicTiltDegrees', label: 'Pelvis tilt', view: 'anterior', screens: REPS, cutoff: 'pelvic_tilt', unit: DEG, margin: 2, signed: true },
  { key: 'lateralFlexionDegrees', label: 'Trunk bending sideways', view: 'anterior', screens: REPS, cutoff: 'lateral_flexion', unit: DEG, margin: 2 },
  { key: 'shoulderTiltDegrees', label: 'Shoulder tilt', view: 'anterior', screens: REPS, cutoff: 'shoulder_tilt', unit: DEG, margin: 2, signed: true },
  ...pair(s => `${s}FootPronation`, s => `${s} foot rolling in`, { view: 'anterior', screens: BOTH, cutoff: 'foot_pronation', unit: HIP, margin: 0.03 }),
  ...pair(s => `${s}FootSupination`, s => `${s} foot rolling out`, { view: 'anterior', screens: BOTH, cutoff: 'foot_supination', unit: HIP, margin: 0.03 }),
  { key: 'squatDrop', label: 'Squat depth', view: 'anterior', screens: ['squat'], limit: SHALLOW.mild, lowerIsWorse: true, unit: 'hip drop (share of standing height)', margin: 0.04 },

  { key: 'trunkLeanDegrees', label: 'Forward trunk lean', view: 'lateral', screens: ['squat'], cutoff: 'squat_trunk_lean', allowance: true, unit: DEG, margin: 4 },
  { key: 'trunkLeanDegrees', label: 'Forward trunk lean', view: 'lateral', screens: UPRIGHT, cutoff: 'trunk_lean', unit: DEG, margin: 4 },
  ...pair(suffixed('tibialAngle'), s => `${s} ankle bend`, { view: 'lateral', screens: BOTH, cutoff: 'tibial_angle', lowerIsWorse: true, unit: DEG, margin: 3 }),
  ...pair(suffixed('heelRise'), s => `${s} heel lift`, { view: 'lateral', screens: BOTH, cutoff: 'heel_rise', unit: HEEL, margin: 0.1 }),
  { key: 'deepestKneeAngle', label: 'Knee angle at the bottom', view: 'lateral', screens: ['squat'], limit: 100, unit: DEG, margin: 5 },
  { key: 'upperTrunkAngle', label: 'Upper back leaning forward', view: 'lateral', screens: UPRIGHT, cutoff: 'upper_trunk', unit: DEG, margin: 4 },
  { key: 'headForwardOffset', label: 'Head forward', view: 'lateral', screens: UPRIGHT, cutoff: 'head_forward', unit: 'head offset (torso lengths)', margin: 0.03, signed: true },

  { key: 'gaitSwingKneeFlexion', label: 'Knee angle in the swing', view: 'lateral', screens: ['gait'], cutoff: 'gait_swing_knee', unit: DEG, margin: 5 },
  { key: 'gaitTrunkLean', label: 'Forward trunk lean', view: 'lateral', screens: ['gait'], cutoff: 'gait_trunk_lean', unit: DEG, margin: 3 },
  { key: 'gaitTibialAngle', label: 'Ankle bend', view: 'lateral', screens: ['gait'], cutoff: 'gait_tibial', lowerIsWorse: true, unit: DEG, margin: 3 },

  { key: 'reachDegrees', label: 'Arm reach', view: 'lateral', screens: ['overhead'], unit: DEG, margin: 6, own: true, more: true },
  { key: 'backArchDegrees', label: 'Leaning back', view: 'lateral', screens: ['overhead'], cutoff: 'back_arch', unit: DEG, margin: 4 },
  { key: 'elbowBendDegrees', label: 'Elbow bend', view: 'lateral', screens: ['overhead'], cutoff: 'elbow_bend', unit: DEG, margin: 8 },

  { key: 'hingeLean', label: 'Forward bend', view: 'lateral', screens: ['hinge'], unit: DEG, margin: 5, own: true, lowerIsWorse: true },
  { key: 'hingeKneeBend', label: 'Knee bend', view: 'lateral', screens: ['hinge'], unit: DEG, margin: 5 },
  { key: 'plankHold', label: 'Time held', view: 'lateral', screens: ['plank'], unit: 'seconds', margin: 5, own: true, more: true },
  { key: 'plankSag', label: 'Hips away from straight', view: 'lateral', screens: ['plank'], unit: DEG, margin: 4, own: true, signed: true },
  { key: 'plankSagChange', label: 'Hips moving during the hold', view: 'lateral', screens: ['plank'], unit: DEG, margin: 4, own: true, signed: true },
  { key: 'catcowRange', label: 'Whole back movement', view: 'lateral', screens: ['catcow'], unit: DEG, margin: CATCOW_MARGIN, own: true, more: true },
  { key: 'catcowLower', label: 'Lower back movement', view: 'lateral', screens: ['catcow'], unit: DEG, margin: CATCOW_MARGIN, more: true },
  { key: 'catcowUpper', label: 'Upper back movement', view: 'lateral', screens: ['catcow'], unit: DEG, margin: CATCOW_MARGIN, more: true },
];

/**
 * Every tracked measurement in a recording, keyed so recordings line up.
 * Empty for recordings made before measurements were stored this way.
 */
export function measurementsOf(a, thresholds) {
  const out = new Map();
  if (a.worst_severity === 'not_assessable') return out;
  (a.views ?? []).forEach((view, i) => {
    for (const m of MEASURES) {
      if (m.view !== view.angle || !m.screens.includes(a.screen_type)) continue;
      // Only the near leg is measured in a side-view squat
      if (m.side && view.angle === 'lateral' && a.screen_type === 'squat' && m.side !== view.near_side) continue;
      const raw = view.metrics?.[m.key];
      if (raw == null) continue;
      // Drift the other way is a different measurement, so here it counts as none
      const value = m.signed ? Math.abs(raw) : m.unit === HIP ? Math.max(0, raw) : raw;
      const own = m.own ? a.limits?.[m.key] ?? null : null;
      const limited = m.limit != null || !!m.cutoff || own !== null;
      const limit = own !== null ? own : limited ? (m.limit ?? thresholds[`${m.cutoff}_mild`]) + (m.allowance ? a.lean_allowance ?? 0 : 0) : null;
      out.set(`${i}:${m.key}`, {
        label: a.views.length > 1 ? `${m.label} (${view.label.toLowerCase()})` : m.label,
        value, limit, margin: m.margin, unit: m.unit, lowerIsWorse: !!(m.lowerIsWorse || m.more), more: !!m.more, own: !!m.own,
        over: !limited ? false : m.own && (m.lowerIsWorse || m.more) ? value < limit : m.lowerIsWorse ? value <= limit : value >= limit,
      });
    }
    if (Number.isFinite(view.spine?.total)) {
      const limit = a.limits?.rounding ?? null, value = shownPercent(view.spine.total) / 100;
      out.set(`${i}:rounding`, {
        label: `Back rounding, experimental${a.views.length > 1 ? ` (${view.label.toLowerCase()})` : ''}`,
        value, limit, margin: 0.15, unit: 'share of own range', lowerIsWorse: false, more: false, own: true, over: limit !== null && value >= limit,
      });
    }
  });
  return out;
}

/** "9%" or "43°" */
export const shortValue = (m, value = m.value) =>
  formatMeasurement({ metric_label: m.unit, metric_value: value }).replace('hips down ', '').split(' ')[0];

/**
 * What changed between two recordings of one test. Null when they can't be
 * compared. `change` is better, worse, same, ok (inside the limit both
 * times), or changed (different, with no limit to say which is better).
 */
export function compareRecordings(now, before, thresholds) {
  const a = measurementsOf(now, thresholds), b = measurementsOf(before, thresholds);
  const rows = [];
  for (const [key, m] of a) {
    const old = b.get(key);
    if (!old) continue;
    const moved = (m.value - old.value) * (m.lowerIsWorse ? -1 : 1); // positive = worse
    const change = m.limit === null && !m.more ? (Math.abs(moved) < m.margin ? 'same' : 'changed')
      : m.limit !== null && !m.own && !m.over && !old.over ? 'ok'
      : Math.abs(moved) < m.margin ? 'same'
      : moved > 0 ? 'worse' : 'better';
    rows.push({ key, label: m.label, now: shortValue(m), before: shortValue(old), limit: m.limit === null ? null : shortValue(m, m.limit), own: m.own, change });
  }
  if (rows.length === 0) return null;
  // Rated measurements decide the verdict; experimental ones only when there are no others
  const rated = rows.filter(r => r.limit !== null), deciding = rated.length ? rated : rows;
  const has = c => deciding.some(r => r.change === c);
  const verdict = has('better') && has('worse') ? 'mixed'
    : has('better') ? 'better' : has('worse') ? 'worse' : has('changed') ? 'changed' : has('same') ? 'same' : 'ok';
  return { verdict, rows };
}
