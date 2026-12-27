/**
 * rerun.js
 * Score a saved calibration recording with the code as it is now.
 */
import { createPart, rateRecording } from '../analysis/session.js';
import { createBodyScale } from '../analysis/body_measurements.js';
import { toSquare } from '../analysis/geometry.js';
import { createReplayRecorder } from '../replay/replay_data.js';
import { BACK_TESTS, isBackTest, toRecord } from '../spine/back_tests.js';
import { typicalHold } from '../spine/back_ratings.js';
import { framesOf } from './trace.js';

/** @returns {Object} an assessment, or {problem} when the app would have asked them to try again */
export function rerun(screen, trace, thresholds) {
  const { profile = {}, baseline = null, lengths = null, spineProblem = null, trackedFraction = 1 } = trace.context;
  if (isBackTest(screen)) {
    const [view] = trace.views;
    // No target: the recording has already ended, and stopping early would hide miscounted reps
    const session = BACK_TESTS[screen].create({ target: 0, baseline, typical: typicalHold(profile) });
    for (const { t, landmarks, back } of framesOf(view)) {
      if (session.update(back ?? { reason: 'noBody' }, t, landmarks, view.info.aspect).done) break;
    }
    const measured = session.startedAt === null ? { problem: 'the test never started' } : session.finish();
    return measured.problem ? { problem: measured.problem } : toRecord(screen, measured, {}, profile);
  }
  const replay = createReplayRecorder();
  const parts = trace.views.map(({ info, ...view }) => {
    const part = createPart(screen, info), bodyScale = lengths ? createBodyScale(lengths, info.scaleSamples) : null;
    replay.startSegment({ aspect: info.aspect, mirrored: false });
    for (const { t, landmarks, back } of framesOf(view)) {
      replay.add(t, landmarks);
      part.add(t, toSquare(landmarks, info.aspect), { back, bodyScale });
    }
    return part;
  });
  return rateRecording({ screen, parts, multi: trace.context.multi, trackedFraction, replay: replay.finish(), settings: { thresholds, profile, lengths, baseline, spineProblem } });
}
