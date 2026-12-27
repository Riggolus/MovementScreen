/**
 * joints.js
 * Which joints each finding is about, for highlighting. First match wins.
 */
import { LM } from '../analysis/joint_angles.js';

const BOTH = name => [LM[`LEFT_${name}`], LM[`RIGHT_${name}`]];
const FINDING_JOINTS = [
  ['Left Knee',        [LM.LEFT_KNEE]],
  ['Right Knee',       [LM.RIGHT_KNEE]],
  ['Left Foot',        [LM.LEFT_ANKLE, LM.LEFT_HEEL]],
  ['Right Foot',       [LM.RIGHT_ANKLE, LM.RIGHT_HEEL]],
  ['Left Heel',        [LM.LEFT_HEEL, LM.LEFT_ANKLE]],
  ['Right Heel',       [LM.RIGHT_HEEL, LM.RIGHT_ANKLE]],
  ['Left Restricted',  [LM.LEFT_ANKLE]],
  ['Right Restricted', [LM.RIGHT_ANKLE]],
  ['Pelvic Tilt',      BOTH('HIP')],
  ['Hip Lateral',      BOTH('HIP')],
  ['Hip Flexion',      BOTH('HIP')],
  ['Squat Depth',      [...BOTH('HIP'), ...BOTH('KNEE')]],
  ['Swing Phase Knee', BOTH('KNEE')],
  ['Dorsiflexion',     BOTH('ANKLE')],
  ['Tibial',           BOTH('ANKLE')],
  ['Head Forward',     BOTH('EAR')],
  ['Elbow',            BOTH('ELBOW')],
  ['Back Arching',     [...BOTH('SHOULDER'), ...BOTH('HIP')]],
  ['Shoulder',         BOTH('SHOULDER')],
  ['Trunk',            [...BOTH('SHOULDER'), ...BOTH('HIP')]],
  ['Spinal',           [...BOTH('SHOULDER'), ...BOTH('HIP')]],
];
export const jointsFor = finding => FINDING_JOINTS.find(([part]) => finding.includes(part))?.[1] ?? [];
