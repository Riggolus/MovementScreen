/**
 * rules.js
 * What docs/plan-rules.md says, as data. Only plan.js reads it, so these tables
 * can move into a database without touching how a plan is chosen.
 */
export const RULES_VERSION = 'draft-6';

export const SEVERITY_POINTS = { mild: 1, moderate: 2, severe: 3 };
export const FOCUS = { most: 2, low_confidence: 0.5, seen_twice: 1, max_age_days: 56 };

// These name every exercise they hold back, new ones included, and a test checks that none is missed
/** Loaded, staggered and one-leg hinges, and rows that hold one. */
const HINGES = ['single-arm-row', 'romanian-deadlift', 'single-leg-deadlift', 'kettlebell-swing',
  'bent-over-row', 'barbell-good-morning', 'stiff-leg-deadlift', 'barbell-deadlift', 'kettlebell-deadlift', 'trap-bar-deadlift', 'kettlebell-sumo-deadlift', 'sumo-deadlift',
  'staggered-deadlift', 'opposite-side-staggered-deadlift', 'same-side-staggered-deadlift', 'dumbbell-single-leg-deadlift', 'opposite-side-single-leg-deadlift', 'same-side-single-leg-deadlift'];
/** A full plank that moves or carries more. */
const FULL_PLANKS = ['push-up', 'close-push-up', 'decline-push-up', 'pike-push-up', 'renegade-row', 'shoulder-tap', 'slow-mountain-climber'];
const OVERHEAD = ['overhead-press', 'neutral-press', 'arnold-press', 'push-press', 'single-arm-press', 'pike-push-up'];
/**
 * code:   what the finding is called in a request
 * name:   matches the name the app gives it
 * seen:   what the person is told. {side} becomes "left ", "right " or nothing
 * train:  [exercise, why], best first
 * blocks: exercises to hold back while it's moderate or severe. Posture only
 */
export const FINDINGS = [
  { code: 'knee_valgus', name: /Knee Valgus/, seen: 'Your {side}knee moved inward', train: [
    ['glute-bridge', 'this strengthens the glutes that help control it'], ['band-walk', 'this works the hip muscles that keep it in line'],
    ['split-squat', 'this trains each leg on its own'], ['single-leg-deadlift', 'this builds control on one leg'], ['squat', 'this practises keeping your knees over your toes'],
    ['clamshell', 'this works the hip muscles that keep it in line'], ['reverse-lunge', 'this trains each leg on its own'], ['step-up', 'this trains each leg on its own']] },
  { code: 'reduced_squat_depth', name: /Reduced Squat Depth/, seen: 'Your squat stopped high', train: [
    ['ankle-rock', 'this helps your ankles bend'], ['goblet-squat', 'the weight in front helps you sit lower'], ['squat', 'this practises going as low as is comfortable'],
    ['side-lunge', 'this opens your hips under control'], ['figure-four-stretch', 'this loosens your hips'],
    ['box-squat', 'the chair gives you a depth to aim for'], ['deep-squat-hold', 'this gets you used to sitting low']] },
  { code: 'forward_trunk_lean', name: /Excessive Forward Trunk Lean$/, seen: 'You leaned far forward', train: [
    ['goblet-squat', 'the weight in front helps you stay upright'], ['plank', 'this strengthens your trunk'], ['dead-bug', 'this strengthens your trunk'],
    ['romanian-deadlift', 'this strengthens your back and hips'], ['ankle-rock', 'this helps your ankles bend']] },
  { code: 'heel_rise', name: /Heel Rise/, seen: 'Your {side}heel came up', train: [
    ['ankle-rock', 'this helps your ankles bend'], ['calf-stretch', 'this loosens your calves'], ['calf-raise', 'this strengthens your calves']] },
  { code: 'restricted_dorsiflexion', name: /Restricted Dorsiflexion/, seen: 'Your {side}ankle bent less than usual', train: [
    ['ankle-rock', 'this helps it bend'], ['calf-stretch', 'this loosens your calves'], ['calf-raise', 'this strengthens your calves']] },
  { code: 'hip_shift', name: /Hip Lateral Shift/, seen: 'Your hips shifted to one side', train: [
    ['side-plank', 'this strengthens the sides of your hips and trunk'], ['band-walk', 'this strengthens the sides of your hips'],
    ['single-leg-deadlift', 'this trains each hip on its own'], ['split-squat', 'this trains each leg on its own'], ['side-leg-raise', 'this strengthens the sides of your hips']] },
  { code: 'pelvic_drop', name: /Pelvic Tilt/, seen: 'Your hips dropped on one side', train: [
    ['side-plank', 'this strengthens the sides of your hips and trunk'], ['band-walk', 'this strengthens the sides of your hips'],
    ['single-leg-deadlift', 'this trains each hip on its own'], ['split-squat', 'this trains each leg on its own'], ['side-leg-raise', 'this strengthens the sides of your hips']] },
  { code: 'side_bend', name: /Lateral Trunk Flexion/, seen: 'Your body bent to one side', train: [
    ['side-plank', 'this strengthens the sides of your trunk'], ['split-squat', 'this practises staying upright on each leg'], ['pallof-press', 'this teaches your trunk to resist turning']] },
  { code: 'asymmetry', name: /^Bilateral .*Asymmetry/, seen: 'Your two sides moved differently', train: [
    ['split-squat', 'this trains each leg on its own'], ['single-leg-deadlift', 'this trains each leg on its own']] },
  { code: 'back_rounding_hinge', name: /Back Rounding in Hinge/, seen: 'Your back rounded as you bent', blocks: HINGES, until: 'you can bend forward with a flat back', train: [
    ['hip-hinge', 'this practises bending from your hips'], ['bird-dog', 'this teaches your back to stay still'], ['glute-bridge', 'this strengthens your hips without loading your back']] },
  { code: 'shallow_hinge', name: /Shallow Hip Hinge/, seen: 'You bent forward less than usual', train: [
    ['hip-hinge', 'this practises bending from your hips'], ['hamstring-stretch', 'this loosens the backs of your legs'], ['romanian-deadlift', 'this strengthens the full movement']] },
  { code: 'short_plank_hold', name: /Short Plank Hold/, seen: 'Your plank was shorter than most', train: [
    ['dead-bug', 'this builds the strength for it'], ['plank', 'this builds it up in short sets'], ['knee-plank', 'this is an easier plank to build from']] },
  { code: 'hips_low_plank', name: /Hips Low in Plank/, seen: 'Your hips dropped in the plank', blocks: FULL_PLANKS, until: 'you can hold a plank without your hips dropping', train: [
    ['dead-bug', 'this teaches your trunk to stay still'], ['bird-dog', 'this teaches your trunk to stay still'], ['plank', 'this practises it in short holds']] },
  { code: 'hips_high_plank', name: /Hips High in Plank/, seen: 'Your hips were high in the plank', train: [['plank', 'this practises a straight line']] },
  { code: 'limited_back_movement', name: /Limited Back Movement/, seen: 'Your back moved less than usual', train: [
    ['cat-cow', 'this moves it gently both ways'], ['childs-pose', 'this loosens it']] },
  { code: 'shoulder_reach', name: /Shoulder Reach (Limited|Uneven)/, seen: 'Your {side}arm stopped short overhead', blocks: OVERHEAD, until: 'you can reach overhead more easily', train: [
    ['wall-slide', 'this practises reaching up'], ['thread-rotation', 'this helps your upper back turn and extend'], ['childs-pose', 'this stretches the sides of your chest'], ['lunge-rotation', 'this opens your upper back'], ['open-book', 'this helps your upper back turn']] },
  { code: 'back_arch_overhead', name: /Back Arching Overhead/, seen: 'You leaned back to reach up', blocks: OVERHEAD, until: 'you can reach overhead without leaning back', train: [
    ['dead-bug', 'this teaches your back to stay still'], ['wall-slide', 'this practises reaching up without arching'], ['plank', 'this strengthens your trunk']] },
];
/** Shown to the person, but no exercise is chosen for them. */
export const NOT_TARGETED = [
  ['foot_pronation', /Foot Pronation/], ['foot_supination', /Foot Supination/], ['shoulder_tilt', /Shoulder Tilt/], ['head_forward', /Head Forward/],
  ['upper_trunk_flexion', /Upper Trunk Flexion/], ['spinal_curvature', /Spinal Segmental/], ['bent_elbows', /Bent Elbows/], ['walking', /\(Gait\)|Swing Phase/],
];

/** Form faults, by their id in an exercise file. */
export const POSTURE_FAULTS = ['back-rounding', 'back-sinking', 'hips-low'];
export const KNEE_FAULTS = ['knees-in', 'left-knee-in', 'right-knee-in', 'knee-in'];

/** When to move on. `good` is a starting value: no research was found for it. */
export const PROGRESS = { sessions: 2, good: 0.8, poor: 0.5, posture_faults: 1, spare: 1, more_reps: 2, more_seconds: 5 };

/** Power needs proof first: a set of any one of these with good form, and none of these findings. */
export const UNLOCK = {
  'squat-jump':       { after: ['squat', 'goblet-squat'], without: ['knee_valgus'], say: 'Jumps open after a camera-checked squat with good form, and knees that stay in line.' },
  'skater-hop':       { after: ['squat', 'goblet-squat'], without: ['knee_valgus'], say: 'Jumps open after a camera-checked squat with good form, and knees that stay in line.' },
  'broad-jump':       { after: ['squat', 'goblet-squat'], without: ['knee_valgus'], say: 'Jumps open after a camera-checked squat with good form, and knees that stay in line.' },
  'kettlebell-swing': { after: ['romanian-deadlift'], without: [], say: 'Swings open after a camera-checked Romanian deadlift with good form.' },
};
/** Never two of these in one session. */
export const JUMPS = ['pogo-hop', 'squat-jump', 'skater-hop', 'broad-jump'];
/** In choosing between exercises: staying with one they know, and not training the same muscle the same way twice. A level is worth 4. */
export const CHOICE = { known: 3, same_work: -15 };
/** Everything else works for power only, or not at all. */
export const CONDITIONING = ['kettlebell-swing'];

/** What each way of using an exercise asks for: [least, most]. */
export const DOSE = {
  learn:        { sets: [2, 3], reps: [8, 12],  rest_s: [45, 60] },
  strength:     { sets: [2, 3], reps: [6, 12],  rest_s: [60, 120] },
  endurance:    { sets: [2, 3], reps: [12, 20], rest_s: [30, 45] },
  core:         { sets: [2, 3], reps: [8, 12],  seconds: [15, 45], rest_s: [30, 45] },
  power:        { sets: [2, 3], reps: [3, 6],   rest_s: [60, 120] },
  conditioning: { sets: [3, 6], rest_s: [20, 40] },
  mobility:     { sets: [1, 2], rest_s: [15, 20] },
};
/**
 * How fast, as [lowering, bottom, lifting, top] in seconds, for exercises that take a tempo. Approved by
 * the coach. A finding the exercise is there to work on comes before the goal.
 */
export const TEMPO = { learn: [3, 0, 1, 0], strength: [3, 0, 1, 0] };
export const TEMPO_FOR = { knee_valgus: [3, 2, 1, 0], forward_trunk_lean: [3, 2, 1, 0], reduced_squat_depth: [1, 2, 1, 0] };

/** One exercise used two ways. */
export const DOSE_BY_USE = {
  'kettlebell-swing': { power: { seconds: 15, rest_s: 90, effort: 'Heavy but fast. Stop while every swing is still sharp.' }, conditioning: { seconds: 20, rest_s: 30, effort: 'Light to moderate. You should be breathing hard.' } },
};

/** How many of each fit. The largest that isn't longer than the time asked for is used. */
export const SESSIONS = [
  { minutes: 10, warm_up: 2, main: 2, core: 1, stretch: 0, core_sets: 1 },
  { minutes: 15, warm_up: 2, main: 2, core: 1, stretch: 1 },
  { minutes: 25, warm_up: 4, main: 4, core: 1, stretch: 1 },
  { minutes: 40, warm_up: 4, main: 5, core: 2, stretch: 2 },
  { minutes: 60, warm_up: 5, main: 7, core: 2, stretch: 3 },
  { minutes: 75, warm_up: 5, main: 8, core: 3, stretch: 3 },
  { minutes: 90, warm_up: 6, main: 9, core: 3, stretch: 4 },
];
export const TIME = { least: 10, most: 90, over: 2 };
/** Long sessions: sets beyond DOSE for main exercises, and longer rests when the goal is strength. */
export const LONG = { from: 60, more_sets: { 1: 0, 2: 1, 3: 1 }, rest_step_s: 15, short_by: 10 };

// ── Two or three exercises in turn ────────────────────────
/**
 * Supersets, by what the main exercises are for. most: how many take turns. between_s: to change over.
 * alone: loaded leg and hip exercises keep their own full rests, as supersets of big lifts may cost some strength.
 */
export const TURNS = {
  strength:  { most: 2, between_s: 30, alone: true },
  endurance: { most: 3, between_s: 15, alone: false },
};
export const TURNS_FROM = { level: 2, triset_minutes: 25 };
/** Each of these asks a lot of the lower back, so never two in turn. */
export const BACK_LOADED = HINGES;
/** A drill in the rest between sets. pair_between_s: to change over when the drill is a main exercise already, so the two take turns. */
export const DRILL = { most: 2, between_s: 12, pair_between_s: 20, reps: 8 };
/**
 * What to do between sets for a finding, best first: [drill, patterns of the exercise it goes with, why].
 * Active drills only, as holding a stretch between sets can weaken the next one.
 */
const LEGS = ['squat', 'single-leg'], ARMS = ['push', 'pull'];
export const CORRECTIVES = {
  knee_valgus: [['band-walk', LEGS, 'this wakes up the hip muscles that keep it in line'], ['glute-bridge', LEGS, 'this wakes up the glutes that help control it']],
  reduced_squat_depth: [['ankle-rock', LEGS, 'this helps your ankles bend before the next set']],
  forward_trunk_lean: [['ankle-rock', LEGS, 'this helps your ankles bend, so you can stay upright'], ['dead-bug', ARMS, 'this teaches your trunk to stay still']],
  heel_rise: [['ankle-rock', LEGS, 'this helps your ankles bend before the next set']],
  restricted_dorsiflexion: [['ankle-rock', LEGS, 'this helps it bend before the next set']],
  hip_shift: [['band-walk', [...LEGS, 'hinge'], 'this wakes up the sides of your hips']],
  pelvic_drop: [['band-walk', [...LEGS, 'hinge'], 'this wakes up the sides of your hips']],
  back_rounding_hinge: [['bird-dog', [...LEGS, 'hinge', 'push'], 'this teaches your back to stay still'], ['cat-cow', ['hinge', ...ARMS], 'this helps you feel where your back is']],
  shallow_hinge: [['leg-swing', ['hinge', ...LEGS], 'this loosens your hips and the backs of your legs']],
  short_plank_hold: [['dead-bug', ARMS, 'this builds the strength for it']],
  hips_low_plank: [['dead-bug', ARMS, 'this teaches your trunk to stay still'], ['bird-dog', ARMS, 'this teaches your trunk to stay still']],
  limited_back_movement: [['cat-cow', ['hinge', ...LEGS, ...ARMS], 'this moves it gently both ways']],
  shoulder_reach: [['wall-slide', ARMS, 'this practises reaching up'], ['thread-rotation', ARMS, 'this helps your upper back turn']],
  back_arch_overhead: [['wall-slide', ARMS, 'this practises reaching up without arching'], ['dead-bug', ARMS, 'this teaches your back to stay still']],
};
/** With nothing found, a mobility goal uses the rests too. */
export const MOBILITY_DRILLS = [['leg-swing', [...LEGS, 'hinge'], 'Loosens your hips while you rest.'], ['wall-slide', ARMS, 'Loosens your shoulders while you rest.']];
/** Form faults the camera sees in a set, by id, and the finding whose drill helps. Used when one keeps coming back during a workout. */
export const FAULT_FINDING = {
  'knees-in': 'knee_valgus', 'left-knee-in': 'knee_valgus', 'right-knee-in': 'knee_valgus', 'knee-in': 'knee_valgus',
  'shift-left': 'hip_shift', 'shift-right': 'hip_shift', 'heels-up': 'heel_rise', 'heel-up': 'heel_rise', 'chest-down': 'forward_trunk_lean',
  'shallow-front': 'reduced_squat_depth', 'shallow-side': 'reduced_squat_depth', 'back-rounding': 'back_rounding_hinge', 'hips-low': 'hips_low_plank',
  'left-behind': 'shoulder_reach', 'right-behind': 'shoulder_reach', 'short-press': 'shoulder_reach',
};

/** Main slots, in the order they fill. The second session of a pair starts with the upper body. */
export const MAIN = {
  legs:  { patterns: ['squat', 'single-leg'], name: 'Legs', why: 'Strengthens your legs.' },
  hinge: { patterns: ['hinge', 'accessory'], muscles: ['glutes', 'hamstrings'], name: 'Hips and glutes', why: 'Strengthens your glutes and the backs of your legs.' },
  push:  { patterns: ['push'], name: 'Push', why: 'Strengthens your chest, shoulders and arms.' },
  pull:  { patterns: ['pull'], name: 'Pull', why: 'Strengthens your upper back.' },
  more:  { patterns: ['single-leg', 'squat', 'accessory'], name: 'More legs', why: 'Gives your legs a second exercise.' },
  push2: { patterns: ['push'], why: 'Gives your chest, shoulders and arms a second exercise.' },
  pull2: { patterns: ['pull'], why: 'Gives your upper back a second exercise.' },
  hinge2: { patterns: ['hinge', 'accessory', 'single-leg'], why: 'Gives your hips and legs more work.' },
  legs3: { patterns: ['squat', 'single-leg', 'accessory'], why: 'Gives your legs more work.' },
};
/** Slots after `more` are for sessions of an hour or longer. */
export const FILL = { 1: ['legs', 'hinge', 'push', 'pull', 'more', 'push2', 'pull2', 'hinge2', 'legs3'], 2: ['push', 'pull', 'legs', 'hinge', 'more', 'push2', 'pull2', 'hinge2', 'legs3'] };
/** Only filled with something different from what's already there. */
export const EXTRA = ['push2', 'pull2', 'hinge2', 'legs3'];
/** The order they're done in, so legs and upper body take turns. */
export const DO = ['legs', 'push', 'hinge', 'pull', 'more', 'push2', 'hinge2', 'pull2', 'legs3'];

export const WHY = {
  raise: 'Gets you warm.', practise: 'Practises the movement before you load it.', mobilise: 'Gets your joints moving.',
  core: 'Strengthens your core.', power: 'Trains speed and power while you are fresh.', conditioning: 'Finishes with something that gets you breathing.', stretch: 'Loosens muscles you just worked.',
};
