/**
 * confidence.js
 * How much a finding can be trusted, which is separate from how serious it is:
 * was the body part clearly tracked, did it repeat, and is it well past the
 * limit? The weights are judgement calls, not validated statistics.
 */
import { LM } from './joint_angles.js';

const JOINTS = 33;
const parts = (...names) => side => names.map(n => LM[`${side}_${n}`]);
/** Joints each measurement is made from. First match wins. */
const MEASURED_FROM = [
  [/Foot |Heel Rise/,                      parts('KNEE', 'ANKLE', 'HEEL')],
  [/Dorsiflexion|Tibial/,                  parts('KNEE', 'ANKLE')],
  [/Knee/,                                 parts('HIP', 'KNEE', 'ANKLE')],
  [/Squat Depth/,                          parts('HIP', 'ANKLE')],
  [/Hip Lateral Shift/,                    parts('HIP', 'ANKLE')],
  [/Pelvic/,                               parts('HIP')],
  [/Hip Flexion/,                          parts('SHOULDER', 'HIP', 'KNEE')],
  [/Shoulder Reach/,                       parts('HIP', 'SHOULDER', 'ELBOW')],
  [/Bent Elbows/,                          parts('SHOULDER', 'ELBOW', 'WRIST')],
  [/Back Arching/,                         parts('SHOULDER', 'HIP')],
  [/Shoulder Flexion/,                     parts('HIP', 'SHOULDER', 'ELBOW')],
  [/Shoulder Tilt/,                        parts('SHOULDER')],
  [/Head|Upper Trunk/,                     parts('EAR', 'SHOULDER')],
  [/Spinal/,                               parts('EAR', 'SHOULDER', 'HIP')],
  [/Trunk/,                                parts('SHOULDER', 'HIP')],
];

function jointsOf(name, nearSide) {
  const from = MEASURED_FROM.find(([pattern]) => pattern.test(name))?.[1];
  if (!from) return [];
  const side = /^(Left|Right) /.exec(name)?.[1].toUpperCase() ?? nearSide?.toUpperCase();
  return side ? from(side) : [...from('LEFT'), ...from('RIGHT')];
}

/** Average visibility (0–1) of the least visible joint, during the given reps. */
function trackingQuality(joints, segment, reps) {
  if (!segment || joints.length === 0) return null;
  let sum = 0, n = 0;
  segment.t.forEach((t, f) => {
    if (reps.length && !reps.some(r => t >= r.start && t <= r.end)) return;
    sum += Math.min(...joints.map(j => segment.vis[f * JOINTS + j])) / 255;
    n++;
  });
  return n ? sum / n : null;
}

// Roughly how far a value can drift from tracking noise alone
const NOISE = [
  [/heel rise/, 0.1], [/depth ratio|hip drop/, 0.03], [/asymmetry/, 0.05], [/normalized|torso lengths/, 0.03],
  [/tilt|lateral flexion/, 2], [/\(deg\)/, 4],
];

/**
 * @param {Object} f - stored finding, named without any view suffix
 * @param {Object} view - the matching entry of `assessment.views`
 * @param {Object} [segment] - the matching replay segment
 * @param {number} [steps] - gait only
 * @returns {{level: 'high'|'medium'|'low', reasons: string[]}}
 */
export function confidenceOf(f, view, segment, steps) {
  const reasons = [];
  let doubt = 0;
  const add = (points, reason) => { doubt += points; reasons.push(reason); };

  const reps = view.reps.filter(r => r.findings.some(x => x.name === f.name));
  const quality = trackingQuality(jointsOf(f.name, view.angle === 'lateral' ? view.near_side : null), segment, reps);
  if (quality !== null && quality < 0.6) add(3, 'this area was hard to see');
  else if (quality !== null && quality < 0.8) add(1, 'this area was not always clear');

  if (steps != null) {
    if (steps < 4) add(1, 'only a few steps were recorded');
  } else if (!(f.reps_total > 1)) add(1, 'it is based on a single rep');
  else if (f.reps_flagged / f.reps_total < 0.5) add(2, 'it showed on fewer than half of your reps');
  else if (f.reps_flagged / f.reps_total < 0.75) add(1, 'it did not show on every rep');

  const noise = NOISE.find(([pattern]) => pattern.test(f.metric_label ?? ''))?.[1];
  if (noise && f.limit != null && Math.abs(f.metric_value - f.limit) < noise) add(1, 'it is close to the limit');

  if (/Foot (Pronation|Supination)/.test(f.name)) add(1, 'foot roll is hard to judge from video');

  return { level: doubt === 0 ? 'high' : doubt < 3 ? 'medium' : 'low', reasons };
}

/** Add `confidence` to every finding. Multi-view names end in " · <view label>". */
export function addConfidence(result, views, replay) {
  return {
    ...result,
    findings: result.findings.map(f => {
      const [name, label] = f.name.split(' · ');
      const i = label ? views.findIndex(v => v.label === label) : 0;
      if (f.confidence) return f; // already worked out, for findings that compare views
      return { ...f, confidence: confidenceOf({ ...f, name }, views[i], replay.segments[i], result.step_count) };
    }),
  };
}

/** "Medium confidence: it is close to the limit." Empty for older records. */
export function confidenceText({ confidence }) {
  if (!confidence) return '';
  const { level, reasons } = confidence;
  const why = reasons.length ? `: ${reasons.join(' and ')}` : '';
  return `${level[0].toUpperCase()}${level.slice(1)} confidence${why}.${level === 'low' ? ' Record again to check.' : ''}`;
}
