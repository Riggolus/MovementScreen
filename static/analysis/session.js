/**
 * session.js
 * From tracked frames to a result. The app feeds this live, and
 * scripts/calibrate.mjs feeds it saved recordings, so both score the same way.
 * Hip hinge, plank and cat-cow have their own sessions in spine/back_tests.js.
 */
import { computeJointAngles } from './joint_angles.js';
import { createAggregator, createGaitAggregator } from './aggregator.js';
import { acceptFrameGait } from './screens.js';
import { createDepthGate } from './depth.js';
import { createRepTracker } from './reps.js';
import { measureReach, reachThresholds, unevenReach } from './overhead.js';
import { leanAllowance } from './body_measurements.js';
import { SCORING_VERSION, worstRating, whyNotAssessable, markNotAssessable } from './ratings.js';
import { addConfidence } from './confidence.js';
import { measureRounding } from '../spine/baseline.js';
import { roundingShapes } from '../spine/back_shape.js';

export const SCREEN_NAMES = { squat: 'Bodyweight Squat', lunge: 'Split Squat', overhead: 'Overhead Reach', gait: 'Gait Analysis' };
export const ANGLE_LABEL = { anterior: 'Anterior', lateral: 'Lateral', '3d': 'Multi-View' };

/**
 * One camera view of a recording.
 * @param {string} screen
 * @param {{angle: string, lateralSide: string|null, leadSide: string, label?: string}} view
 */
export function createPart(screen, view) {
  const gait = screen === 'gait', name = SCREEN_NAMES[screen] ?? screen;
  const aggregator = gait ? createGaitAggregator(name) : createAggregator(name);
  const reps = createRepTracker(), spineFrames = [], gate = gait ? null : createDepthGate(screen, view);
  let frames = 0, bodyFrames = 0;
  return {
    view, aggregator, spineFrames,
    /** Reps finished so far. */
    get count() { return reps.count; },
    /** Frames taken in the working position. */
    get frames() { return frames; },
    get bodyFrames() { return bodyFrames; },
    finishReps: () => reps.finish(),
    /**
     * @param {number} t - ms since recording began
     * @param {Array} square - landmarks from toSquare()
     * @param {{back?: Object|null, bodyScale?: Object|null}} extra - back is from measureBack()
     */
    add(t, square, { back = null, bodyScale = null } = {}) {
      if (gait) {
        const { inFrame, relAnkleY } = acceptFrameGait(square, view.lateralSide);
        if (inFrame) { aggregator.addFrame(computeJointAngles(square), relAnkleY); frames++; }
        return { repDone: false };
      }
      const lateral = view.angle === 'lateral';
      const bodyFit = bodyScale?.update(square, 1, lateral ? view.lateralSide : null);
      const { accepted, depthRatio, drop, tooShallow } = gate(square, t);
      // Only the bottom of the squat is rated
      if (back && lateral && accepted) spineFrames.push({ t, curve: back.curve, points: back.points, reason: back.reason });
      const repDone = reps.update(t, accepted);
      // Skip frames where a limb looks longer than it can be (tracking glitch)
      const atDepth = accepted && (bodyFit?.plausible ?? true);
      const angles = computeJointAngles(square, bodyFit?.body);
      if (drop !== undefined) angles.hipDrop = drop;
      const reach = screen === 'overhead' ? measureReach(square, view) : null;
      if (reach) {
        const { raised, height, ...measured } = reach;
        Object.assign(angles, measured, { reachHeight: height });
        if (!raised) aggregator.addStanding(measured.trunkForwardDegrees);
      }
      if (atDepth) {
        if (bodyFit?.body) bodyFrames++;
        aggregator.addFrame(angles, depthRatio, t);
        frames++;
      }
      return { repDone, angles, atDepth, depthRatio, tooShallow: !!tooShallow };
    },
  };
}

function mergeViews(results, screen) {
  const labelled = key => results.flatMap(r => (r[key] ?? []).map(f => ({ ...f, name: `${f.name} · ${r._label}` })));
  const findings = labelled('findings');
  return {
    screen_name: SCREEN_NAMES[screen] ?? screen, screen_type: screen, camera_angle: '3d',
    frame_count: results.reduce((n, r) => n + r.frame_count, 0),
    scoring_version: SCORING_VERSION,
    worst_severity: worstRating(findings), has_findings: findings.length > 0,
    findings, one_off: labelled('one_off'), stats: results.flatMap(r => r.stats ?? []),
    is_3d: true, saved: false,
  };
}

/**
 * @param {Object} rec
 * @param {string} rec.screen
 * @param {Object[]} rec.parts - from createPart(), in filming order
 * @param {boolean} rec.multi - multi-view
 * @param {number} rec.trackedFraction - share of the recording the person was found in
 * @param {Object} rec.replay - with one segment per part, for how clearly each joint was seen
 * @param {{thresholds, profile, lengths, baseline, spineProblem}} rec.settings - baseline only if the back was followed
 * @returns {Object} an assessment, without the details of when and how it was saved
 */
export function rateRecording({ screen, parts, multi, trackedFraction, replay, settings }) {
  const { thresholds, profile, lengths = null, baseline = null, spineProblem = null } = settings;
  const personal = screen === 'overhead' ? reachThresholds(profile) : {}, limits = { ...thresholds, ...personal };
  const allowance = lengths && screen === 'squat' ? leanAllowance(lengths) : 0;

  const viewOf = (r, { view, spineFrames }, label) => {
    const reps = r.reps ?? [];
    let rounding = null; // stays null when it wasn't attempted, as in front views or without a baseline
    if (view.angle === 'lateral' && screen === 'squat') {
      if (spineProblem) rounding = { problem: spineProblem };
      else if (baseline) rounding = measureRounding(spineFrames, reps, baseline);
    }
    const shapes = baseline ? roundingShapes(spineFrames, reps, baseline, rounding) : [];
    return { label, angle: r.camera_angle ?? view.angle, near_side: view.angle === 'lateral' ? view.lateralSide : null, metrics: r.metrics ?? {}, reps,
      ...(rounding && { spine: rounding }), ...(shapes.length && { back_shapes: shapes }) };
  };

  let result, views;
  if (multi) {
    const results = parts.map(p => Object.assign(
      p.aggregator.finalize(p.view.angle, screen, limits, p.view.angle === 'lateral' ? p.view.lateralSide : null, allowance, p.finishReps()),
      { _label: p.view.label }));
    views = results.map((r, i) => viewOf(r, parts[i], r._label));
    // Leave out angles with too little data rather than rate them
    const usable = results.filter(r => !whyNotAssessable({ screen, frameCount: r.frame_count, trackedFraction: 1 }));
    result = mergeViews(usable, screen);
    if (screen === 'overhead') {
      const reachOf = side => { const i = parts.findIndex(p => p.view.angle === 'lateral' && p.view.lateralSide === side); return usable.includes(results[i]) ? results[i].metrics.reachDegrees : NaN; };
      const uneven = unevenReach(reachOf('left'), reachOf('right'));
      if (uneven) result.findings.push(uneven);
      result.worst_severity = worstRating(result.findings);
      result.has_findings = result.findings.length > 0;
    }
    result.skipped_views = results.filter(r => !usable.includes(r)).map(r => r._label);
  } else {
    const [part] = parts, { angle, lateralSide } = part.view;
    result = screen === 'gait' ? part.aggregator.finalize(lateralSide, thresholds)
      : part.aggregator.finalize(angle, screen, limits, angle === 'lateral' && ['squat', 'overhead'].includes(screen) ? lateralSide : null, allowance, part.finishReps());
    views = [viewOf(result, part, ANGLE_LABEL[result.camera_angle])];
  }
  if (screen === 'overhead') result.limits = { reachDegrees: personal.shoulder_reach_mild };
  delete result.metrics; // now held per view
  delete result.reps;

  const reason = whyNotAssessable({ screen, frameCount: result.frame_count, stepCount: result.step_count, trackedFraction });
  if (reason) result = markNotAssessable(result, reason);
  result = addConfidence(result, views, replay);
  return {
    ...result, views,
    near_side: result.camera_angle === 'lateral' ? parts[0].view.lateralSide : null,
    lead_side: screen === 'lunge' ? parts[0].view.leadSide : null,
    lean_allowance: allowance,
    // The lean allowance only affects side views
    body_measurements_used: parts.some(p => p.bodyFrames > 0) || (allowance > 0 && result.camera_angle !== 'anterior'),
  };
}
