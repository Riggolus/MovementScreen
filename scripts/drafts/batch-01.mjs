/**
 * batch-01.mjs
 * The first drafts for the coach to check. Write them out with: node scripts/drafts/build.mjs batch-01
 * An entry with `like` copies the camera rules of an exercise in the library, so its limits are provisional.
 */
import { side, straight, front, between, sweep, round, mix, FEET, UP } from './figure.mjs';

// ── Shapes used more than once ────────────────────────────
const KNEEL = { t: 0, s: -90, toe: [-12, 3] }, SEAT = [[-32, 0], [-32, -42], [6, -42], [6, 0]], HAND = [30, -1];
const quad = o => side({ hip: [-20, -47], lean: 84, arms: { to: HAND }, legs: KNEEL, ...o });
const lying = o => side({ hip: [0, -9], lean: -90, arms: [86, 90], legs: { at: [38, -6] }, ...o });
const bridge = (top, o) => { const lean = mix(-90, -112, top), r = lean * Math.PI / 180; return side({ hip: [-50 - 50 * Math.sin(r), -9 + 50 * Math.cos(r)], lean, neck: -90, arms: [86, 90], legs: { at: [40, -6] }, ...o }); };
const plank = o => straight({ arms: { to: [50, -2] }, ...o });
const swap = p => ({ ...p, nearLeg: p.farLeg, farLeg: p.nearLeg, nearArm: p.farArm, farArm: p.nearArm });
const still = (a, b) => between(5, a, b);
const walk = (arms, far = arms) => { const a = side({ hip: [0, -88], arms, far, legs: { at: [18, -6] }, farLeg: { at: [-20, -9], toe: [12, 8] } }), b = side({ arms, far, legs: { at: FEET }, farLeg: { t: 18, s: -30 } }); return round(2.4, a, b, swap(a), swap(b)); };
const onSide = o => ({ ...side({ hip: [0, -14], lean: 90, arms: { to: [82, -3], b: 1 }, far: { to: [24, -3] }, legs: { t: -86, s: -86, toe: [-6, 6] } }), ...o });
const props = (demo, ...list) => ({ ...demo, props: list });
const wall = x => [[x, 0], [x, -175]];
const squatTo = (k, arms, o) => side({ hip: [mix(0, -28, k), mix(-90.5, -52, k)], lean: mix(2, 30, k), arms, ...o });

const K = 'Knee', H = 'Hip', B = 'Lower back', N = 'Upper back or neck', S = 'Shoulder', F = 'Foot or ankle';
const DB = ['dumbbell', 'kettlebell'], LEGS = [K, H, B, F];
const reps = (sets, n, rest_s) => ({ sets, reps: n, rest_s }), time = (sets, seconds, rest_s, each_side) => ({ sets, seconds, ...(each_side && { each_side }), rest_s });
const main = (pattern, level, muscles, equipment, pain, o = {}) => ({ phase: 'main', pattern, goals: ['strength'], equipment, muscles, level, easier: [], harder: [], avoid_with_pain: pain, helps: [], ...o });
const move = (muscles, pain = [], o = {}) => ({ ...main('mobility', 1, muscles, [], pain), phase: 'warm-up', goals: ['mobility'], ...o });
const stretch = (muscles, equipment = [], pain = [], o = {}) => ({ ...main('stretch', 1, muscles, equipment, pain), phase: 'cool-down', goals: ['mobility'], ...o });
const core = { goals: ['core'] };
/** Feet wide, seen from the front. Leaning forward, the trunk looks shorter. */
const sumo = sweep(4, k => {
  const p = front({ hipY: mix(-87, -56, k), feet: [34, 34], l: [mix(6, -10, k), mix(-8, -12, k)] }), down = mix(0, 50 * (1 - Math.cos(48 * Math.PI / 180)), k), low = ([x, y]) => [x, Math.round((y + down) * 10) / 10];
  return { ...p, head: low([p.head[0], p.head[1] + mix(0, 4, k)]), trunk: [p.trunk[0], low(p.trunk[1])], nearArm: p.nearArm.map(low) };
});
/**
 * The traditional deadlift. Hips go back as in every hinge, but the knees bend to reach the floor. Studies measured
 * averages from about 55 to 108 degrees of bend, and a trunk 58 degrees from upright (41 in a squat). See docs/exercise-structure.md.
 */
const DEADLIFT = {
  start_say: 'Go. Hips back, then bend your knees to reach the floor.',
  reps: { lateral: { measure: 'trunk_lean', tried_at: 20, up_at: 26, down_at: 36 } },
  missed_say: 'Not far enough to count. Push your hips back and go down to the floor.',
  faults: [
    { id: 'squatting', name: 'Squatting instead of hinging', cue: 'Push your hips back more, and bend your knees less.', now: 'Hips back', measure: 'knee_bend', over: 115, during: 'bottom' },
    { id: 'upright', name: 'Hips going down, not back', cue: 'Push your hips back, and let your chest come forward.', measure: 'trunk_lean', under: 44, during: 'bottom', unless: 'squatting' },
    { id: 'straight-legs', name: 'Legs too straight', cue: 'Bend your knees more as you reach for the floor.', measure: 'knee_bend', under: 45, during: 'bottom' },
  ],
};

/** Squats with a weight can't hold their arms out to the camera. */
const LOADED = { goals: ['strength'], muscles: ['quads', 'glutes', 'upper back'], camera: 'Phone at hip height, about 2 m away, with your whole body in view.' };
/** Staggered and one-legged ones are categories of their own under a movement pattern, or a pattern of their own: [family, stance?]. */
const STANCES = {
  'dumbbell-split-squat': ['squat', 'staggered'], 'bulgarian-split-squat': ['squat', 'staggered'], 'reverse-lunge': ['lunge'], 'forward-lunge': ['lunge'],
  'walking-lunge': ['lunge'], 'curtsy-lunge': ['lunge'], 'step-up': ['step-up'], 'single-leg-balance': ['balance'], 'single-leg-sit-to-stand': ['squat', 'single'],
  'staggered-deadlift': ['hinge', 'staggered'], 'single-leg-glute-bridge': ['bridge', 'single'], 'marching-bridge': ['bridge', 'single'],
};
/**
 * Camera-coached: only what differs from another exercise.
 * parent: it's the same movement, so it also uses that one's recorded technique. without: checks that don't apply to it. change: checks with another limit or words.
 * like:   only the camera rules are copied. tracking: the ones this movement has for itself.
 */
const COACHED = [
  // Squats
  { id: 'box-squat', parent: 'squat', name: 'Squat to a chair', summary: 'A squat with a chair to aim for, so you always know how low to go', equipment: ['chair'], level: 1, harder: ['squat'],
    steps: ['Stand just in front of a chair, with your feet shoulder-width apart.', 'Push your hips back until you touch the seat lightly.', 'Stand up again without resting on it.'], safety: 'Use a chair that can\'t slide, against a wall if possible.', start: 'Go. Touch the seat lightly, then stand up.',
    demo: props(sweep(4, k => side({ hip: [mix(0, -29, k), mix(-90.5, -51, k)], lean: mix(2, 32, k), arms: [mix(4, 82, k), mix(14, 86, k)] })), [[-52, 0], [-52, -42], [-14, -42], [-14, 0]]) },
  { id: 'dumbbell-squat', parent: 'squat', ...LOADED, name: 'Dumbbell squat', summary: 'Leg strength with a weight in each hand', equipment: ['dumbbell'], level: 2, easier: ['goblet-squat'], harder: ['front-squat', 'back-squat'],
    steps: ['Hold a dumbbell in each hand, by your sides.', 'Push your hips back and bend your knees, keeping your chest up.', 'Push the floor away to stand up.'], safety: 'Let the weights hang straight down. Don\'t let them pull your back round.', demo: sweep(4, k => squatTo(k, [2, 4])) },
  { id: 'front-squat', parent: 'squat', ...LOADED, name: 'Barbell front squat', summary: 'A barbell in front keeps you upright and works your quads and upper back', equipment: ['barbell'], level: 3, easier: ['goblet-squat', 'dumbbell-squat'], pain: ['Upper back or neck'],
    steps: ['Rest the bar on the front of your shoulders, with your elbows high.', 'Sit straight down, keeping your elbows up.', 'Push the floor away to stand up.'], safety: 'Use a rack with safety bars. If your elbows drop, the weight is too heavy.', demo: sweep(4, k => side({ hip: [mix(0, -26, k), mix(-90.5, -50, k)], lean: mix(2, 22, k), arms: [78, 200] })) },
  { id: 'back-squat', parent: 'squat', ...LOADED, name: 'Barbell back squat', summary: 'The classic heavy squat, for your whole lower body', equipment: ['barbell'], level: 3, easier: ['goblet-squat', 'dumbbell-squat'], pain: ['Upper back or neck', 'Shoulder'],
    steps: ['Rest the bar across your upper back, not on your neck, and hold it tight.', 'Take a breath, brace your stomach, and sit down and back.', 'Drive up through your whole foot.'], safety: 'Use a rack with safety bars set just below your lowest point.', demo: sweep(4, k => side({ hip: [mix(0, -30, k), mix(-90.5, -50, k)], lean: mix(4, 38, k), arms: [mix(-20, 14, k), mix(170, 200, k)] })) },
  { id: 'heel-elevated-squat', parent: 'squat', without: ['heels-up'], name: 'Heels-up squat', summary: 'Raised heels let stiff ankles squat deeper, and work your quads harder', level: 2, easier: ['squat'],
    steps: ['Stand with your heels on a thick book or a small plate, feet hip-width apart.', 'Sit straight down, keeping your chest tall.', 'Push through your whole foot to stand.'], safety: 'The book must not slide. Stop if the front of your knees hurts.',
    demo: props(sweep(3.5, k => side({ hip: [mix(0, -20, k), mix(-94, -50, k)], lean: mix(2, 18, k), arms: [mix(10, 84, k), mix(16, 88, k)], legs: { at: [0, -12], toe: [14, 11] } })), [[-8, 0], [-8, -6], [4, -6], [4, 0]]) },
  // Split squats
  { id: 'dumbbell-split-squat', like: 'split-squat', name: 'Dumbbell split squat', summary: 'One leg at a time, with a weight in each hand', equipment: ['dumbbell'], level: 2, easier: ['split-squat'], harder: ['bulgarian-split-squat'],
    steps: ['Hold a dumbbell in each hand and take a long step, with your {side} foot in front.', 'Drop straight down until your back knee is just above the floor.', 'Push through your front foot to stand up.'], safety: 'Master it without weights first. Put them down if you wobble.' },
  // Hinges and bridges
  // Soft knees: the hips go back and the knees stay almost as they were
  { id: 'good-morning', parent: 'hip-hinge', dose: reps(2, 8, 60), name: 'Bodyweight good morning', summary: 'A hip hinge with your arms crossed, for the backs of your legs', goals: ['strength'], equipment: [], level: 1, easier: ['hip-hinge'], harder: ['romanian-deadlift'], camera: 'Phone between knee and hip height, about 2.5 m away. Stand side-on.',
    steps: ['Stand with your feet hip-width apart, your knees soft and your arms crossed on your chest.', 'Push your hips back and tip forward with a flat back. Your knees stay almost still.', 'Squeeze your glutes to stand tall.'], safety: 'Stop as soon as your back wants to round.', demo: sweep(4, k => side({ hip: [mix(0, -20, k), mix(-90.5, -84, k)], lean: mix(2, 68, k), arms: [mix(20, 80, k), mix(150, 200, k)] })) },
  { id: 'barbell-good-morning', parent: 'hip-hinge', dose: reps(2, 8, 60), name: 'Barbell good morning', summary: 'A hip hinge with the bar on your back, for your hamstrings, glutes and back', goals: ['strength'], muscles: ['hamstrings', 'glutes', 'back'], equipment: ['barbell'], level: 3, easier: ['good-morning', 'romanian-deadlift'], pain: ['Upper back or neck', 'Shoulder'], camera: 'Phone between knee and hip height, about 2.5 m away. Stand side-on.',
    steps: ['Rest the bar across your upper back, not on your neck, with your feet hip-width apart and your knees soft.', 'Brace your stomach, then push your hips back and tip forward with a flat back.', 'Stop when you feel your hamstrings, then drive your hips forward to stand tall.'], safety: 'Start with the empty bar, inside a rack with safety bars. Stop if your back rounds.', demo: sweep(4, k => side({ hip: [mix(0, -20, k), mix(-90.5, -84, k)], lean: mix(4, 66, k), arms: [mix(-20, 42, k), mix(170, 228, k)] })) },
  { id: 'stiff-leg-deadlift', parent: 'hip-hinge', dose: reps(2, 8, 60), name: 'Stiff-leg deadlift', summary: 'A Romanian deadlift with straighter legs, for a longer stretch of your hamstrings', goals: ['strength'], muscles: ['hamstrings', 'glutes', 'back'], equipment: [['dumbbell', 'kettlebell', 'barbell']], level: 3, easier: ['romanian-deadlift'],
    change: { squatting: { cue: 'Keep your legs straighter, with just a soft bend.', now: 'Legs straighter', over: 30 } },
    steps: ['Hold the weight in front of your thighs, with your feet hip-width apart and only a slight bend in your knees.', 'Push your hips back and lower the weight, keeping your back flat and your knees as they are.', 'Stop when you feel your hamstrings, then drive your hips forward to stand up.'], safety: 'Use less weight than for a Romanian deadlift. Don\'t lock your knees, and stop if your back rounds.',
    demo: sweep(4, k => side({ hip: [mix(0, -15, k), mix(-90.8, -88.5, k)], lean: mix(2, 70, k), arms: [mix(3, -3, k), mix(3, -3, k)] })) },
  // From the floor: the knees bend too
  { id: 'barbell-deadlift', like: 'romanian-deadlift', tracking: DEADLIFT, name: 'Barbell deadlift', summary: 'The traditional deadlift from the floor, for your whole back and legs', muscles: ['glutes', 'hamstrings', 'quads', 'back'], equipment: ['barbell'], level: 3, easier: ['romanian-deadlift', 'kettlebell-deadlift'], pain: ['Hip', 'Knee'], camera: 'Phone at knee height, about 2.5 m away. Stand side-on, with your whole body in view.',
    steps: ['Stand with the bar over the middle of your feet, and lift it once to stand tall. Your reps count from there.', 'Push your hips back, then bend your knees to lower the bar to the floor, close to your legs.', 'Keep your back flat and your stomach braced, and push the floor away to stand up.'], safety: 'Learn this with light weight and, ideally, a coach. Never lift with a rounded back.',
    demo: sweep(4, k => side({ hip: [mix(0, -28, k), mix(-90.5, -60, k)], lean: mix(2, 62, k), arms: [mix(3, -4, k), mix(3, -4, k)] })) },
  { id: 'kettlebell-deadlift', parent: 'barbell-deadlift', name: 'Kettlebell deadlift', summary: 'Learn to lift from the floor with a flat back', equipment: [DB], level: 2, easier: ['hip-hinge', 'romanian-deadlift'], harder: ['barbell-deadlift', 'kettlebell-swing'],
    steps: ['Stand with the weight between your feet, and lift it once to stand tall. Your reps count from there.', 'Push your hips back, then bend your knees to lower it between your feet.', 'Keep your back flat and push the floor away to stand up.'], safety: 'Keep the weight close. Stop if your back rounds.',
    demo: sweep(3.5, k => side({ hip: [mix(0, -30, k), mix(-90.5, -62, k)], lean: mix(2, 58, k), arms: [mix(3, 0, k), mix(3, 0, k)] })) },
  { id: 'trap-bar-deadlift', parent: 'barbell-deadlift', name: 'Trap bar deadlift', summary: 'The traditional deadlift, standing inside the bar with a handle on each side', equipment: ['trap bar'], level: 2, easier: ['romanian-deadlift', 'kettlebell-deadlift'], harder: ['barbell-deadlift'],
    steps: ['Stand in the middle of the bar and lift it once to stand tall. Your reps count from there.', 'Push your hips back, then bend your knees to lower the bar to the floor.', 'Keep your back flat and your stomach braced, and push the floor away to stand up.'], safety: 'Hold the handles in the middle, so the bar stays level. Stop if your back rounds.',
    demo: sweep(4, k => side({ hip: [mix(0, -28, k), mix(-90.5, -59, k)], lean: mix(2, 57, k), arms: [mix(3, 0, k), mix(3, 0, k)] })) },
  // One leg does most of the work
  { id: 'staggered-deadlift', like: 'single-leg-deadlift', name: 'Staggered deadlift', summary: 'Mostly one leg, with the other foot behind for balance', equipment: [DB], level: 2, easier: ['romanian-deadlift'], harder: ['single-leg-deadlift'],
    steps: ['Stand on your {side} leg, with the toes of your other foot just behind your heel.', 'Push your hips back and slide the weight down your thigh.', 'Push through your {side} foot to stand tall.'], safety: 'Keep both hips facing forward. Go only as low as a flat back allows.',
    demo: sweep(4, k => side({ hip: [mix(0, -20, k), mix(-90, -82, k)], lean: mix(2, 66, k), arms: [mix(4, 0, k), 4], legs: { at: FEET }, farLeg: { at: [-22, -12], toe: [10, 11] } })) },
  { id: 'weighted-glute-bridge', like: 'glute-bridge', name: 'Weighted glute bridge', summary: 'A glute bridge with a weight on your hips', equipment: ['mat', ['dumbbell', 'kettlebell', 'barbell']], level: 2, easier: ['glute-bridge'], harder: ['hip-thrust'],
    steps: ['Lie on your back with your knees bent, and hold a weight across the front of your hips.', 'Push through your heels and lift your hips into a straight line.', 'Lower slowly.'], safety: 'Put a towel under the weight, and hold it the whole time.', demo: sweep(4, k => bridge(k, { arms: [mix(92, 100, k), 95] })) },
  // Push-ups
  { id: 'incline-push-up', like: 'push-up', name: 'Incline push-up', summary: 'Hands on a chair or bench makes a push-up easier, with the same body line', equipment: [['chair', 'bench']], level: 1, easier: ['wall-push-up'], harder: ['push-up'],
    steps: ['Put your hands on the edge of a chair or bench and walk your feet back into a straight line.', 'Lower your chest towards the edge.', 'Push back up until your arms are straight.'], safety: 'Put it against a wall so it can\'t slide.', lean: 38,
    demo: props(sweep(4, k => straight({ up: mix(40, 25, k), arms: { to: [30, -45] } })), [[24, 0], [24, -43], [62, -43], [62, 0]]) },
  { id: 'close-push-up', like: 'push-up', name: 'Close-grip push-up', summary: 'Narrow hands move the work to the backs of your arms', level: 2, easier: ['push-up'], muscles: ['triceps', 'chest', 'shoulders'],
    steps: ['Get into a high plank with your hands just inside your shoulders.', 'Lower yourself with your elbows brushing your ribs.', 'Push back up until your arms are straight.'], safety: 'Move your hands wider if your wrists or elbows hurt.' },
  // Presses
  { id: 'neutral-press', like: 'overhead-press', name: 'Palms-in overhead press', summary: 'An overhead press that many shoulders find more comfortable', equipment: ['dumbbell'], level: 2, easier: ['wall-slide'], harder: ['overhead-press'],
    steps: ['Hold a dumbbell at each shoulder, palms facing each other.', 'Tighten your stomach, then press both up until your arms are straight.', 'Lower slowly to your shoulders.'], safety: 'Start light. Stop if your lower back arches or your shoulders pinch.' },
  { id: 'arnold-press', like: 'overhead-press', name: 'Arnold press', summary: 'A press that turns your palms as you go, for the whole shoulder', equipment: ['dumbbell'], level: 2, easier: ['neutral-press', 'overhead-press'],
    steps: ['Hold the dumbbells in front of your shoulders, palms facing you.', 'Open your elbows out and turn your palms forward as you press up.', 'Reverse it on the way down.'], safety: 'Use less weight than for a normal press, and turn smoothly.' },
  // Rows
  { id: 'bent-over-row', like: 'single-arm-row', name: 'Bent-over row', summary: 'Both arms together, for your whole upper back', equipment: [['dumbbell', 'barbell']], level: 2, easier: ['band-row', 'single-arm-row'], both: true,
    steps: ['Hold the weight with both hands, push your hips back and lean forward with a flat back.', 'Pull your elbows up towards your hips and squeeze your shoulder blades.', 'Lower until your arms are straight.'], safety: 'Keep your stomach tight. Stop if your lower back hurts.',
    demo: sweep(3.5, k => side({ hip: [-20, -82], lean: 62, arms: [mix(0, -62, k), mix(2, 14, k)] })) },
];

/** Demo and timer. [id, name, summary, planning, steps, safety, dose, cues, demo] */
const GUIDED = [
  // Squats
  ['wall-sit', 'Wall sit', 'Leg endurance without moving your knees', main('squat', 1, ['quads', 'glutes'], [], [K], { goals: ['strength', 'endurance'], easier: ['box-squat'] }),
    ['Lean your back flat against a wall and walk your feet out.', 'Slide down until your knees are bent as far as is comfortable, up to a right angle.', 'Hold, with your weight in your heels.'], 'Sit higher if your knees hurt. Slide up before you are exhausted.', time(2, 30, 45), ['Slide down and hold.', 'Back flat. Keep breathing.'],
    props(still(side({ hip: [-40, -52], lean: 0, arms: [6, 8], legs: { at: [4, -6] } }), side({ hip: [-40, -49], lean: 0, arms: [6, 8], legs: { at: [4, -6] } })), wall(-50))],
  ['sumo-squat', 'Wide squat', 'A wide stance that also works your inner thighs', main('squat', 1, ['adductors', 'glutes', 'quads'], [], [K, H], { easier: ['squat'] }),
    ['Stand with your feet wide and your toes turned out.', 'Lower your hips straight down, with your knees following your toes.', 'Squeeze your glutes to stand up.'], 'Take a narrower stance if your hips pinch.', time(2, 30, 45), ['Down between your feet, and up.', 'Knees out over your toes.'],
    sweep(3.5, k => front({ hipY: mix(-82, -54, k), feet: [38, 38], l: [mix(20, 40, k), mix(-40, -60, k)] }))],
  ['sit-to-stand', 'Sit to stand', 'The gentlest squat, and one you use every day', main('squat', 1, ['quads', 'glutes'], ['chair'], [K], { harder: ['box-squat', 'squat'] }),
    ['Sit near the front of a chair with your feet under your knees.', 'Lean forward and stand up, without your hands if you can.', 'Sit down slowly.'], 'Put the chair against a wall. Push off your thighs if you need to.', time(2, 30, 45), ['Lean forward and stand. Sit down slowly.', 'Slowly down. No dropping.'],
    props(sweep(3.5, k => side({ hip: [mix(0, -30, k), mix(-90.5, -48, k)], lean: mix(2, 24, k), arms: [mix(6, 40, k), mix(12, 60, k)], legs: { at: [6, -6] } })), [[-56, 0], [-56, -40], [-16, -40], [-16, 0]])],
  // One leg
  ['reverse-lunge', 'Reverse lunge', 'Stepping back is kinder to your knees than stepping forward', main('single-leg', 2, ['glutes', 'quads'], [], [K, H, F], { goals: ['strength', 'balance'], easier: ['split-squat'], harder: ['walking-lunge'] }),
    ['Stand tall with your feet hip-width apart.', 'Step back with one foot and lower that knee towards the floor.', 'Push through your front foot to stand, then change legs.'], 'Hold on to something if you feel unsteady.', time(2, 40, 45), ['Step back, down, and stand. Change legs.', 'Push through your front heel.'],
    round(5, side({}), side({ hip: [-20, -52], lean: 8, legs: { at: FEET }, farLeg: { at: [-64, -17], toe: [9, 15] } }), side({}), side({ hip: [-20, -52], lean: 8, farLeg: { at: FEET }, legs: { at: [-64, -17], toe: [9, 15] } }))],
  ['forward-lunge', 'Forward lunge', 'Leg strength, and control as you slow yourself down', main('single-leg', 2, ['quads', 'glutes'], [], [K, H, F], { goals: ['strength', 'balance'], easier: ['split-squat', 'reverse-lunge'], harder: ['walking-lunge'] }),
    ['Stand tall with your feet hip-width apart.', 'Take a long step forward and lower your back knee towards the floor.', 'Push off your front foot to come back, then change legs.'], 'Take a longer step if your front heel lifts.', time(2, 40, 45), ['Long step, down, and push back. Change legs.', 'Quiet feet. Stay tall.'],
    round(5, side({ hip: [-20, -90.5], legs: { at: [-20, -6] } }), side({ hip: [4, -52], lean: 5, legs: { at: [32, -6] }, farLeg: { at: [-34, -17], toe: [9, 15] } }), side({ hip: [-20, -90.5], legs: { at: [-20, -6] } }), side({ hip: [4, -52], lean: 5, farLeg: { at: [32, -6] }, legs: { at: [-34, -17], toe: [9, 15] } }))],
  ['walking-lunge', 'Walking lunge', 'Lunges that keep moving, for strength and stamina', main('single-leg', 3, ['quads', 'glutes'], [], [K, H, F], { goals: ['strength', 'endurance'], easier: ['reverse-lunge', 'forward-lunge'] }),
    ['Take a long step and lower your back knee towards the floor.', 'Push up and step straight through into the next lunge.', 'Turn round when you run out of room.'], 'You need about five clear metres.', time(2, 40, 60), ['Step, down, and through.', 'Chest up. Long steps.'],
    round(4, side({ hip: [-6, -52], lean: 4, legs: { at: [26, -6] }, farLeg: { at: [-46, -17], toe: [9, 15] } }), side({ legs: { at: FEET }, farLeg: { t: 70, s: -10 } }), side({ hip: [-6, -52], lean: 4, farLeg: { at: [26, -6] }, legs: { at: [-46, -17], toe: [9, 15] } }), side({ farLeg: { at: FEET }, legs: { t: 70, s: -10 } }))],
  ['step-up', 'Step-up', 'Climbing strength, one leg at a time', main('single-leg', 2, ['quads', 'glutes'], ['bench'], [K, H, F], { goals: ['strength', 'balance'], easier: ['split-squat'] }),
    ['Put your whole {side} foot on a low bench or a stair.', 'Push through that heel to stand up on it.', 'Lower yourself slowly with the same leg.'], 'Use a step no higher than your knee, that can\'t tip.', time(2, 30, 45, true), ['Push through the top foot. Slowly down.', 'Don\'t bounce off the bottom foot.'],
    props(sweep(3.5, k => side({ hip: [mix(-8, 18, k), mix(-86, -119, k)], lean: mix(16, 3, k), legs: { at: [18, -35] }, farLeg: { at: [mix(-18, 14, k), mix(-7, -37, k)] } })), [[6, 0], [6, -29], [48, -29], [48, 0]])],
  ['bulgarian-split-squat', 'Rear-foot-raised split squat', 'Puts most of the work on your front leg', main('single-leg', 3, ['quads', 'glutes'], [['chair', 'bench']], [K, H, F], { goals: ['strength', 'balance'], easier: ['split-squat', 'dumbbell-split-squat'] }),
    ['Stand a long step in front of a chair, with your {side} foot forward and the top of your other foot on the seat.', 'Lower yourself straight down.', 'Push through your front foot to stand.'], 'Put the chair against a wall, and hold on to something at first.', time(2, 30, 60, true), ['Straight down, and drive up.', 'Weight on your front foot.'],
    props(sweep(3.5, k => side({ hip: [mix(-4, -10, k), mix(-83, -54, k)], lean: mix(5, 14, k), legs: { at: [24, -6] }, farLeg: { at: [-56, -47], toe: [-13, 4] } })), [[-86, 0], [-86, -42], [-50, -42], [-50, 0]])],
  ['curtsy-lunge', 'Curtsy lunge', 'Works the sides of your hips as you cross behind', main('single-leg', 2, ['glutes', 'quads', 'adductors'], [], [K, H], { easier: ['reverse-lunge'] }),
    ['Stand with your feet hip-width apart.', 'Step one foot back and across behind the other, and bend both knees.', 'Push through your front foot to stand, then change sides.'], 'Take a smaller cross if your knee twists or hurts.', time(2, 40, 45), ['Cross behind, down, and stand. Change sides.', 'Hips facing forward.'],
    round(5, front({ l: [40, -50] }), front({ hipY: -64, x: -4, feet: [16, -34], l: [40, -50] }), front({ l: [40, -50] }), front({ hipY: -64, x: 4, feet: [-34, 16], l: [40, -50] }))],
  ['single-leg-sit-to-stand', 'One-leg sit to stand', 'Tests and builds the strength of each leg on its own', main('single-leg', 3, ['quads', 'glutes'], ['chair'], [K, H, F], { goals: ['strength', 'balance'], easier: ['sit-to-stand', 'split-squat'] }),
    ['Sit near the front of a chair and lift your other foot, leaving your {side} foot on the floor.', 'Lean forward and stand up on that leg.', 'Sit down as slowly as you can.'], 'Put the chair against a wall. Use a higher seat if you drop.', time(2, 30, 60, true), ['Stand on one leg. Slowly down.', 'Knee over your toes.'],
    props(sweep(4, k => side({ hip: [mix(8, -30, k), mix(-90, -48, k)], lean: mix(6, 30, k), arms: [mix(50, 88, k), 90], legs: { at: [6, -6] }, farLeg: { t: mix(35, 84, k), s: mix(20, 74, k) } })), [[-56, 0], [-56, -40], [-16, -40], [-16, 0]])],
  ['single-leg-balance', 'One-leg balance', 'Steadier ankles and hips', main('single-leg', 1, ['ankles', 'glutes'], [], [F], { goals: ['balance'], harder: ['single-leg-deadlift'] }),
    ['Stand on your {side} leg, close to a wall or chair.', 'Lift your other foot and keep your hips level.', 'Look at one spot. Close your eyes to make it harder.'], 'Keep something within reach to hold on to.', time(2, 30, 20, true), ['Lift your other foot and hold.', 'Stand tall. Hips level.'],
    still(side({ arms: [30, 40], far: [-30, -20], farLeg: { t: 58, s: -16 } }), side({ lean: 4, arms: [38, 48], far: [-38, -28], farLeg: { t: 64, s: -12 } }))],
  // Hinges
  ['single-leg-glute-bridge', 'One-leg glute bridge', 'Shows whether one side of your hips is stronger', main('hinge', 2, ['glutes', 'hamstrings'], ['mat'], [B], { easier: ['glute-bridge'], harder: ['hip-thrust'] }),
    ['Lie on your back with your {side} foot flat, and lift your other foot.', 'Push through your {side} heel and lift your hips.', 'Lower slowly, keeping your hips level.'], 'Go back to two legs if your hamstring cramps.', time(2, 30, 45, true), ['Push up through your heel. Slowly down.', 'Keep your hips level.'],
    sweep(3, k => bridge(k, { farLeg: { t: mix(125, 118, k), s: mix(125, 112, k) } }))],
  ['hip-thrust', 'Hip thrust', 'The strongest glute exercise, with your back on a bench', main('hinge', 2, ['glutes', 'hamstrings'], ['bench'], [B, N], { easier: ['glute-bridge', 'weighted-glute-bridge'] }),
    ['Sit with your shoulder blades against a bench, knees bent and feet flat.', 'Drive through your heels until your hips are level with your shoulders.', 'Lower slowly. Hold a weight on your hips to make it harder.'], 'The bench must not slide. Keep your chin tucked.', time(2, 30, 60), ['Drive up and squeeze. Slowly down.', 'Ribs down at the top.'],
    props(sweep(3.5, k => { const lean = mix(-48, -90, k), r = lean * Math.PI / 180; return side({ hip: [-50 - 50 * Math.sin(r), -45 + 50 * Math.cos(r)], lean, neck: mix(-20, -60, k), arms: [mix(60, 92, k), 92], legs: { at: [42, -6] } }); }), [[-92, 0], [-92, -38], [-52, -38], [-52, 0]])],
  ['marching-bridge', 'Marching bridge', 'Holding a bridge while your feet take turns, for steady hips', main('hinge', 2, ['glutes', 'hamstrings', 'abdominals'], ['mat'], [B], { goals: ['strength', 'core'], easier: ['glute-bridge'], harder: ['single-leg-glute-bridge'] }),
    ['Lift your hips into a bridge and hold them there.', 'Raise one knee over your hip, without letting your hips drop.', 'Put it down and change legs.'], 'Lower your hips and rest if your back takes over.', time(2, 30, 45), ['Hips up. March slowly.', 'Don\'t let your hips drop.'],
    round(4, bridge(1), bridge(1, { legs: { t: 160, s: 80 } }), bridge(1), bridge(1, { farLeg: { t: 160, s: 80 } }))],
  // The wide stance is a movement of its own. From the side the thighs point at the phone, so their angle can't be trusted
  ['kettlebell-sumo-deadlift', 'Kettlebell sumo deadlift', 'A wide stance from the floor, with your chest more upright', main('hinge', 2, ['glutes', 'adductors', 'quads'], [DB], [B, H, K], { easier: ['hip-hinge', 'sumo-squat'], harder: ['sumo-deadlift'] }),
    ['Stand with your feet wide and your toes turned out, with the weight between your feet.', 'Push your hips back and bend your knees out over your toes to take hold with a flat back.', 'Push the floor apart and stand tall, then lower it the same way.'], 'Take a narrower stance if your hips pinch. Stop if your back rounds.', time(2, 30, 60), ['Hips back, knees out. Push the floor apart.', 'Flat back. Knees over your toes.'], sumo, { by_reps: true }],
  ['sumo-deadlift', 'Sumo deadlift', 'A barbell deadlift with a wide stance and your hands inside your knees', main('hinge', 3, ['glutes', 'adductors', 'quads', 'back'], ['barbell'], [B, H, K], { easier: ['kettlebell-sumo-deadlift'] }),
    ['Stand with your feet wide, your toes turned out and your shins close to the bar.', 'Push your hips back and your knees out, and hold the bar with your hands inside your knees.', 'Brace, push the floor apart and stand tall. Lower it under control.'], 'Learn this with light weight and, ideally, a coach. Keep your toes clear of the plates.', time(2, 30, 90), ['Brace. Push the floor apart.', 'Knees out. Bar close to your legs.'], sumo, { by_reps: true }],
  ['hamstring-walkout', 'Hamstring walkout', 'Small steps out from a bridge, for strong hamstrings without equipment', main('hinge', 2, ['hamstrings', 'glutes'], ['mat'], [B, K], { easier: ['glute-bridge'] }),
    ['Lift your hips into a bridge.', 'Walk your heels away in small steps, keeping your hips up.', 'Walk them back in.'], 'Take fewer steps if your hamstrings cramp.', time(2, 30, 45), ['Small steps out, then back in.', 'Hips up the whole time.'],
    sweep(5, k => bridge(mix(0.95, 0.6, k), { legs: { at: [mix(38, 74, k), -6], toe: [mix(15, 8, k), mix(5, -11, k)] }, farLeg: { at: [mix(38, 68, k), -6], toe: [mix(15, 8, k), mix(5, -11, k)] } }))],
  // Push
  ['wall-push-up', 'Wall push-up', 'The easiest push-up, standing up', main('push', 1, ['chest', 'shoulders', 'triceps'], [], [S], { harder: ['incline-push-up', 'knee-push-up'] }),
    ['Stand an arm\'s length from a wall, with your hands on it at chest height.', 'Bend your elbows and bring your chest towards the wall in one line.', 'Push back until your arms are straight.'], 'Stand closer if your shoulders hurt.', time(2, 30, 45), ['Chest to the wall, and push away.', 'One straight line.'],
    props(sweep(3, k => straight({ ankle: [-45, -6], toe: [15, 5], up: mix(74, 66, k), arms: { to: [42, -124] } })), wall(46))],
  ['decline-push-up', 'Feet-raised push-up', 'Raised feet put more weight on your chest and shoulders', main('push', 3, ['chest', 'shoulders', 'triceps'], [['chair', 'bench']], [S, B], { easier: ['push-up'] }),
    ['Put your feet on a chair or bench and your hands under your shoulders.', 'Lower your chest towards the floor in one straight line.', 'Push back up.'], 'Get into place slowly. Stop when your hips start to sag.', time(2, 30, 60), ['Slowly down, and push.', 'Hips in line.'],
    props(sweep(3.5, k => straight({ ankle: [-78, -50], up: mix(2, -13, k), arms: { to: [57, -2] }, neck: mix(88, 98, k) })), [[-98, 0], [-98, -39], [-66, -39], [-66, 0]])],
  ['pike-push-up', 'Pike push-up', 'Overhead strength without weights', main('push', 3, ['shoulders', 'triceps'], ['mat'], [S, N], { easier: ['push-up', 'overhead-press'] }),
    ['Start in a high plank and walk your feet in until your hips are high.', 'Bend your elbows and lower the top of your head towards the floor.', 'Push back up.'], 'Lower slowly, and never drop onto your head or neck.', time(2, 20, 60), ['Head towards the floor. Push up.', 'Hips high.'],
    sweep(3.5, k => side({ hip: [mix(-10, -6, k), mix(-84, -80, k)], lean: mix(130, 148, k), arms: { to: [36, -2] }, legs: { at: [-45, -11], toe: [5, 10] } }))],
  ['floor-press', 'Dumbbell floor press', 'A chest press where the floor protects your shoulders', main('push', 2, ['chest', 'triceps', 'shoulders'], ['mat', DB], [S], { easier: ['knee-push-up'], harder: ['dumbbell-bench-press'] }),
    ['Lie on your back with your knees bent, a weight in each hand and your upper arms on the floor.', 'Press the weights up until your arms are straight.', 'Lower until your upper arms touch the floor lightly.'], 'Roll to your side to get up. Never drop the weights by your head.', time(2, 30, 60), ['Press up. Slowly down.', 'Wrists straight.'],
    sweep(3.5, k => lying({ arms: [mix(180, 98, k), 180] }))],
  ['dumbbell-bench-press', 'Dumbbell bench press', 'Chest strength, with each arm doing its own share', main('push', 2, ['chest', 'triceps', 'shoulders'], ['bench', 'dumbbell'], [S], { easier: ['floor-press'] }),
    ['Lie on a bench with your feet flat and a dumbbell in each hand above your chest.', 'Lower them to the sides of your chest, with your elbows a little below your shoulders.', 'Press back up.'], 'Pick a weight you can lower safely by yourself.', time(2, 30, 60), ['Lower slowly, and press.', 'Shoulder blades back.'],
    props(sweep(3.5, k => side({ hip: [0, -49], lean: -90, arms: [mix(180, 78, k), 180], legs: { at: [33, -6] } })), [[-80, 0], [-80, -41], [10, -41], [10, 0]])],
  ['push-press', 'Push press', 'Your legs help you press more weight overhead', main('push', 3, ['shoulders', 'triceps', 'quads'], [['dumbbell', 'kettlebell', 'barbell']], [S, N, B, K], { goals: ['strength', 'power'], easier: ['overhead-press'] }),
    ['Hold the weights at your shoulders.', 'Dip your knees a little, then drive up hard.', 'Use that push to press overhead. Lower to your shoulders with soft knees.'], 'Keep the dip short and straight. Stop if your back arches.', time(2, 20, 90), ['Dip, drive and press.', 'Fast up, slowly down.'],
    round(3, side({ arms: [40, 172] }), side({ hip: [-5, -80], lean: 2, arms: [40, 172] }), side({ arms: [110, 176] }), side({ arms: [177, 179] }), side({ arms: [110, 176] }))],
  ['single-arm-press', 'Single-arm overhead press', 'One side at a time, so your trunk has to stay steady', main('push', 2, ['shoulders', 'triceps', 'abdominals'], [DB], [S, N, B], { goals: ['strength', 'core'], easier: ['neutral-press'] }),
    ['Hold a weight at your {side} shoulder and tighten your stomach.', 'Press it up until your arm is straight, without leaning.', 'Lower slowly.'], 'Use less weight if you lean to the side.', time(2, 30, 45, true), ['Press up. Slowly down.', 'Stay tall. Don\'t lean.'],
    sweep(3.5, k => side({ arms: [mix(40, 177, k), mix(172, 179, k)], far: [4, 12] }))],
  ['bench-dip', 'Bench dip', 'The backs of your arms, using a chair or bench', main('push', 2, ['triceps', 'chest', 'shoulders'], [['chair', 'bench']], [S], { easier: ['incline-push-up'] }),
    ['Sit on the edge of a chair with your hands beside your hips, then slide forward off it.', 'Bend your elbows straight back and lower a little.', 'Push up until your arms are straight.'], 'Stay shallow. Stop if the front of your shoulders hurts.', time(2, 30, 60), ['A little down, and push up.', 'Hips close to the chair.'],
    props(sweep(3, k => side({ hip: [-10, mix(-52, -34, k)], lean: 0, arms: { to: [-24, -51] }, legs: { at: [58, -6] } })), [[-62, 0], [-62, -46], [-22, -46], [-22, 0]])],
  // Pull
  ['band-pulldown', 'Band pulldown', 'The first step towards a pull-up', main('pull', 1, ['lats', 'biceps', 'upper back'], ['band', 'mat'], [S], { harder: ['chin-up'] }),
    ['Fix the band to something solid above your head, and kneel facing it.', 'Pull your elbows down to your sides.', 'Let your arms go back up slowly.'], 'Check the band for tears, and that what holds it can\'t move.', time(2, 30, 45), ['Elbows down to your sides. Slowly up.', 'Shoulders away from your ears.'],
    sweep(3.5, k => side({ hip: [0, -47], lean: 4, arms: [mix(160, 14, k), mix(160, 150, k)], legs: KNEEL }))],
  ['pull-up', 'Pull-up', 'Lifting your whole body, palms facing away', main('pull', 3, ['lats', 'upper back', 'biceps'], ['pull-up bar'], [S], { easier: ['band-pulldown', 'chin-up'] }),
    ['Hang from the bar with your palms facing away, a little wider than your shoulders.', 'Pull your chest up towards the bar.', 'Lower yourself all the way, slowly.'], 'Check that the bar is fixed. Step down, don\'t drop.', time(2, 20, 90), ['Pull your chest to the bar. Slowly down.', 'No swinging.'],
    props(sweep(4, k => side({ hip: [mix(0, -6, k), mix(-77, -110, k)], lean: mix(0, 4, k), arms: { to: [6, -180] }, legs: { t: 14, s: -78 } })), [[-10, -183], [22, -183]])],
  ['chin-up', 'Chin-up', 'A pull-up with your palms facing you, which most people find easier', main('pull', 3, ['biceps', 'lats', 'upper back'], ['pull-up bar'], [S], { easier: ['band-pulldown', 'dead-hang'], harder: ['pull-up'] }),
    ['Hang from the bar with your palms facing you, shoulder-width apart.', 'Pull until your chin is over the bar.', 'Lower yourself all the way, slowly.'], 'Start with only the lowering part, from a chair, if you can\'t pull up yet.', time(2, 20, 90), ['Chin over the bar. Slowly down.', 'Elbows to your ribs.'],
    props(sweep(4, k => side({ hip: [mix(0, -8, k), mix(-77, -112, k)], lean: mix(0, 6, k), arms: { to: [8, -180] }, legs: { t: 24, s: -66 } })), [[-10, -183], [24, -183]])],
  ['dead-hang', 'Dead hang', 'Grip strength, and a stretch for your shoulders', main('pull', 1, ['forearms', 'lats'], ['pull-up bar'], [S], { goals: ['strength', 'mobility'], harder: ['chin-up'] }),
    ['Hold the bar with both hands and let your feet leave the floor.', 'Keep your shoulders slightly pulled down.', 'Breathe and hang.'], 'Leave your toes on a chair if it\'s too much. Step down, don\'t drop.', time(2, 20, 45), ['Hang tall, and breathe.', 'Shoulders a little down.'],
    props(still(side({ hip: [0, -77], lean: 0, arms: { to: [4, -180] }, legs: { t: 12, s: -78 } }), side({ hip: [4, -77], lean: -3, arms: { to: [4, -180] }, legs: { t: 16, s: -74 } })), [[-12, -183], [20, -183]])],
  ['band-pull-apart', 'Band pull-apart', 'Works the muscles between your shoulder blades', main('pull', 1, ['upper back', 'shoulders'], ['band'], [S], { harder: ['band-row'] }),
    ['Hold a band in front of your chest with straight arms.', 'Pull your hands apart until the band touches your chest.', 'Let it come back slowly.'], 'Use a lighter band if your shoulders lift.', time(2, 30, 30), ['Pull apart, and slowly back.', 'Shoulders down.'],
    sweep(3, k => front({ l: [mix(50, 88, k), mix(-62, 90, k)] }))],
  ['band-face-pull', 'Band face pull', 'Upper back and the backs of your shoulders, for better posture', main('pull', 1, ['upper back', 'shoulders'], ['band'], [S, N], { easier: ['band-pull-apart'] }),
    ['Fix the band at head height and hold it with both hands.', 'Pull it towards your face, with your elbows high and wide.', 'Let it go back slowly.'], 'Check the band for tears. Keep it clear of your eyes.', time(2, 30, 45), ['Pull to your face, elbows high.', 'Squeeze your shoulder blades.'],
    sweep(3, k => side({ arms: [mix(92, 62, k), mix(96, 165, k)] }))],
  ['chest-supported-row', 'Chest-supported row', 'A row that takes your lower back out of it', main('pull', 2, ['upper back', 'lats', 'biceps'], ['bench', DB], [S, N], { easier: ['band-row'], harder: ['bent-over-row'] }),
    ['Set a bench to a slope and lie on it face down, with a weight in each hand.', 'Pull your elbows up and back.', 'Lower until your arms are straight.'], 'Keep your chest on the bench. Stop if your neck strains.', time(2, 30, 60), ['Elbows up and back. Slowly down.', 'Chest stays on the bench.'],
    props(sweep(3.5, k => side({ hip: [-22, -58], lean: 50, arms: [mix(0, -58, k), mix(0, 10, k)], legs: { at: [-52, -11], toe: [6, 10] } })), [[-20, 0], [-20, -48], [32, -88]])],
  ['straight-arm-pulldown', 'Straight-arm band pulldown', 'Works your lats without tiring your arms', main('pull', 2, ['lats', 'abdominals'], ['band'], [S], { easier: ['band-pulldown'] }),
    ['Fix the band above head height and stand facing it, leaning forward a little.', 'With straight arms, pull your hands down to your thighs.', 'Let them rise slowly.'], 'Check the band for tears. Keep your ribs down.', time(2, 30, 45), ['Straight arms, down to your thighs.', 'Ribs down.'],
    sweep(3.5, k => side({ hip: [-6, -89], lean: 16, arms: [mix(128, 8, k), mix(132, 14, k)] }))],
  ['renegade-row', 'Plank row', 'A row and a plank in one', main('pull', 3, ['upper back', 'lats', 'abdominals'], ['dumbbell', 'mat'], [S, B], { goals: ['strength', 'core'], easier: ['high-plank', 'single-arm-row'] }),
    ['Get into a high plank with your hands on two dumbbells and your feet wide.', 'Pull one dumbbell to your ribs without turning your hips.', 'Put it down quietly and change sides.'], 'Use dumbbells with flat sides, so they can\'t roll.', time(2, 30, 60), ['Row one side, then the other.', 'Hips still.'],
    round(4, plank({ up: 21, arms: { to: [48, -8] } }), plank({ up: 21, arms: [-72, 10], far: { to: [48, -8] } }), plank({ up: 21, arms: { to: [48, -8] } }), plank({ up: 21, arms: { to: [48, -8] }, far: [-72, 10] }))],
  // Smaller muscles
  ['biceps-curl', 'Biceps curl', 'Strengthens the fronts of your arms', main('accessory', 1, ['biceps'], [['dumbbell', 'kettlebell', 'barbell', 'band']], [], { harder: ['chin-up'] }),
    ['Stand tall with a weight in each hand, palms forward.', 'Bend your elbows and lift the weights to your shoulders.', 'Lower slowly until your arms are straight.'], 'Keep your elbows by your sides, and don\'t swing.', time(2, 30, 45), ['Curl up. Slowly down.', 'Elbows still.'],
    sweep(3, k => side({ arms: [mix(3, 14, k), mix(8, 158, k)] }))],
  ['hammer-curl', 'Hammer curl', 'A curl with your palms facing in, for your upper arms and forearms', main('accessory', 1, ['biceps', 'forearms'], [DB], [], { easier: ['biceps-curl'] }),
    ['Stand tall with a weight in each hand, palms facing your body.', 'Curl one up to your shoulder without turning your hand.', 'Lower it slowly and change arms.'], 'Stand still. Use less weight if you swing.', time(2, 30, 45), ['One arm, then the other.', 'Thumbs up. Elbows still.'],
    round(4, side({}), side({ arms: [8, 85], far: [4, 14] }), side({ arms: [14, 156], far: [4, 14] }), side({ arms: [8, 85], far: [4, 14] }), side({}), side({ arms: [4, 14], far: [8, 85] }), side({ arms: [4, 14], far: [14, 156] }), side({ arms: [4, 14], far: [8, 85] }))],
  ['triceps-extension', 'Overhead triceps extension', 'Strengthens the backs of your arms', main('accessory', 2, ['triceps'], [DB], [S, N]),
    ['Hold one weight with both hands and lift it overhead.', 'Bend your elbows and lower it behind your head.', 'Straighten your arms again.'], 'Hold it firmly. Stop if your shoulders pinch or your back arches.', time(2, 30, 45), ['Lower behind your head, and up.', 'Elbows pointing up.'],
    sweep(3.5, k => side({ arms: [mix(178, 168, k), mix(180, 298, k)] }))],
  ['lateral-raise', 'Side raise', 'Builds the sides of your shoulders', main('accessory', 1, ['shoulders'], [['dumbbell', 'band']], [S]),
    ['Stand tall with a light weight in each hand.', 'Lift your arms out to the sides, no higher than your shoulders.', 'Lower slowly.'], 'Go lighter than you think. Stop if your shoulders pinch.', time(2, 30, 45), ['Out to the sides. Slowly down.', 'Soft elbows.'],
    sweep(3, k => front({ l: [mix(8, 86, k), mix(4, 82, k)] }))],
  ['clamshell', 'Clamshell', 'Wakes up the sides of your hips, which keep your knees in line', main('accessory', 1, ['glutes'], ['mat'], [H], { harder: ['band-walk', 'side-leg-raise'] }),
    ['Lie on your side with your knees bent and your feet together, your {side} side on top.', 'Keep your feet touching and lift your top knee.', 'Lower it slowly.'], 'Don\'t let your hips roll back.', time(2, 30, 20, true), ['Open your knee, and slowly close.', 'Hips stacked. Don\'t roll back.'],
    sweep(3, k => onSide({ farLeg: [[0, -12], [-32, -7], [-62, -6], [-72, -3]], nearLeg: [[0, -14], [mix(-32, -27, k), mix(-10, -42, k)], [-62, -8], [-72, -5]] }))],
  ['side-leg-raise', 'Side-lying leg raise', 'Strengthens the sides of your hips', main('accessory', 1, ['glutes'], ['mat'], [H], { easier: ['clamshell'], harder: ['side-plank'] }),
    ['Lie on your side with your legs straight, your {side} side on top.', 'Lift your top leg, with your toes pointing forward.', 'Lower it slowly without resting.'], 'Lift only as high as your hips stay still.', time(2, 30, 20, true), ['Lift, and slowly down.', 'Toes forward. Hips still.'],
    sweep(3, k => { const low = side({ hip: [0, -14], lean: 90, legs: { t: -86, s: -86, toe: [-6, 6] } }), up = side({ hip: [0, -16], lean: 90, legs: { t: mix(-88, -124, k), s: mix(-88, -124, k), toe: [-7, 4] } }); return onSide({ farLeg: low.nearLeg, nearLeg: up.nearLeg }); })],
  ['single-leg-calf-raise', 'One-leg calf raise', 'Twice the work for your calf, and better balance', main('accessory', 2, ['calves'], [], [F], { goals: ['strength', 'balance'], easier: ['calf-raise'], harder: ['pogo-hop'] }),
    ['Stand on your {side} foot and hold a wall or chair lightly.', 'Rise onto your toes as high as you can.', 'Lower slowly until your heel touches the floor.'], 'Stop if your heel or the back of your ankle hurts.', time(2, 30, 30, true), ['All the way up. Slowly down.', 'Push through your big toe.'],
    between(3, side({ arms: [60, 92], farLeg: { t: 14, s: -70 } }), side({ hip: [4, -98], arms: [66, 96], legs: { at: [5, -13.4], toe: [10, 12.4] }, farLeg: { t: 14, s: -70 } }))],
  ['toe-raise', 'Toe raise', 'Strengthens your shins, for walking, running and landing', main('accessory', 1, ['shins'], [], [F]),
    ['Lean your back against a wall with your feet a step in front.', 'Lift your toes as high as you can, with your heels down.', 'Lower them slowly.'], 'Step closer to the wall if it\'s too hard.', time(2, 30, 30), ['Toes up. Slowly down.', 'Knees straight.'],
    props(between(2.6, side({ hip: [-22, -88], lean: -4, legs: { at: [0, -6] } }), side({ hip: [-22, -88], lean: -4, legs: { at: [0, -6], toe: [13, -8] } })), wall(-34))],
  ['donkey-kick', 'Donkey kick', 'Glute strength on hands and knees', main('accessory', 1, ['glutes'], ['mat'], [B, K], { harder: ['single-leg-glute-bridge'] }),
    ['Get onto your hands and knees.', 'Keep your {side} knee bent and push that foot up towards the ceiling.', 'Lower it without touching the floor.'], 'Stop before your lower back arches.', time(2, 30, 20, true), ['Push your heel up. Slowly down.', 'Stomach tight. Back still.'],
    sweep(3, k => quad({ legs: { t: mix(0, -84, k), s: mix(-90, -174, k), toe: mix([-12, 3], [-14, -4], k) }, farLeg: KNEEL }))],
  // Core
  ['high-plank', 'High plank', 'A plank on your hands, and the start of every push-up', main('core', 1, ['abdominals', 'shoulders'], ['mat'], [S, B], { ...core, easier: ['knee-plank'], harder: ['shoulder-tap', 'push-up'] }),
    ['Put your hands under your shoulders and step your feet back.', 'Make one straight line from head to heels.', 'Hold, and keep breathing.'], 'Stop when your hips start to sag.', time(2, 20, 45), ['Straight line, and hold.', 'Push the floor away.'], still(plank({}), plank({ up: 18 }))],
  ['knee-plank', 'Knee plank', 'An easier plank, to learn the straight line', main('core', 1, ['abdominals'], ['mat'], [S, B], { ...core, easier: ['dead-bug'], harder: ['plank'] }),
    ['Rest on your forearms and knees, with your elbows under your shoulders.', 'Lower your hips into a straight line from head to knees.', 'Hold, and keep breathing.'], 'Put a towel under your knees. Stop if your lower back hurts.', time(2, 20, 30), ['Hips in line, and hold.', 'Squeeze your glutes.'],
    still(...[16, 15.2].map(up => { const r = up * Math.PI / 180; return side({ hip: [-46 + 43 * Math.cos(r), -5 - 43 * Math.sin(r)], lean: 90 - up, arms: [4, 88], legs: { t: up - 90, s: -112 } }); }))],
  ['shoulder-tap', 'Plank shoulder tap', 'Keeping still while your hands move, for a steadier trunk', main('core', 2, ['abdominals', 'shoulders'], ['mat'], [S, B], { ...core, easier: ['high-plank'], harder: ['renegade-row'] }),
    ['Get into a high plank with your feet wide.', 'Touch one hand to the opposite shoulder without tipping.', 'Put it down and change hands.'], 'Go slowly. Put your knees down if your hips swing.', time(2, 30, 45), ['Tap, down, and change.', 'Hips still.'],
    round(3.6, plank({}), plank({ arms: [36, 196], far: { to: [50, -2] } }), plank({}), plank({ arms: { to: [50, -2] }, far: [36, 196] }))],
  ['slow-mountain-climber', 'Mountain climber', 'A plank with one knee at a time coming forward', main('core', 2, ['abdominals', 'hip flexors', 'shoulders'], ['mat'], [S, B], { goals: ['core', 'endurance'], easier: ['high-plank'] }),
    ['Get into a high plank.', 'Bring one knee slowly towards your chest.', 'Step it back and change legs.'], 'Keep your hips low and level. Rest when they rise.', time(2, 30, 45), ['Knee in, back, and change.', 'Shoulders over your hands.'],
    (() => { const a = plank({ farLeg: { t: 50, s: -96, toe: [-3, 10] } }); return round(3.6, plank({}), a, plank({}), swap(a)); })()],
  ['hollow-hold', 'Hollow hold', 'A strong hold for the front of your trunk', main('core', 3, ['abdominals'], ['mat'], [B, N], { ...core, easier: ['dead-bug', 'reverse-crunch'] }),
    ['Lie on your back and press your lower back into the floor.', 'Lift your shoulders and straight legs, with your arms by your ears.', 'Hold, and keep your lower back down.'], 'Bend your knees or raise your legs if your back lifts off.', time(2, 20, 45), ['Lower back down, and hold.', 'Keep breathing.'],
    still(side({ hip: [0, -9], lean: -74, neck: -70, arms: [-108, -106], legs: { t: 104, s: 102 } }), side({ hip: [0, -9], lean: -72, neck: -68, arms: [-112, -110], legs: { t: 107, s: 105 } }))],
  ['reverse-crunch', 'Reverse crunch', 'Works your lower stomach without pulling on your neck', main('core', 2, ['abdominals'], ['mat'], [B], { ...core, easier: ['heel-tap'], harder: ['hollow-hold'] }),
    ['Lie on your back with your knees over your hips.', 'Curl your knees towards your chest until your hips lift a little.', 'Lower slowly, without swinging.'], 'Make it smaller if your lower back arches.', time(2, 30, 45), ['Curl up. Slowly down.', 'No swinging.'],
    sweep(3, k => side({ hip: [mix(0, -3, k), mix(-9, -18, k)], lean: mix(-90, -80, k), neck: -90, arms: [mix(86, 74, k), mix(90, 86, k)], legs: { t: mix(172, 214, k), s: mix(88, 118, k) } }))],
  ['curl-up', 'Curl-up', 'A small lift that is gentle on your back', main('core', 1, ['abdominals'], ['mat'], [N], { ...core, harder: ['reverse-crunch'] }),
    ['Lie on your back with one knee bent and your hands under your lower back.', 'Lift your head and shoulders a little, keeping your neck long.', 'Hold for a few seconds, then lower.'], 'Lift from your chest, not your neck.', time(2, 30, 30), ['A small lift, hold, and lower.', 'Chin tucked. Breathe.'],
    between(4, side({ hip: [0, -9], lean: -90, arms: [80, 98], farLeg: { t: 89, s: 90 }, legs: { at: [38, -6] } }), side({ hip: [0, -9], lean: -74, neck: -66, arms: [66, 98], farLeg: { t: 89, s: 90 }, legs: { at: [38, -6] } }))],
  ['bear-hold', 'Bear hold', 'Hands and toes, knees just off the floor', main('core', 2, ['abdominals', 'shoulders', 'quads'], ['mat'], [S, K], { ...core, easier: ['bird-dog'], harder: ['shoulder-tap'] }),
    ['Get onto your hands and knees with your toes tucked under.', 'Lift your knees a hand\'s width off the floor.', 'Hold, with your back flat.'], 'Put your knees down if your wrists hurt.', time(2, 20, 45), ['Knees just off the floor, and hold.', 'Flat back. Breathe.'],
    between(5, quad({ legs: { t: 0, s: -98, toe: [3, 8] } }), quad({ hip: [-20, -53], lean: 88, legs: { t: 4, s: -94, toe: [3, 9] } }))],
  ['farmer-carry', 'Farmer carry', 'Walk tall with heavy weights, for grip, trunk and posture', main('core', 2, ['forearms', 'abdominals', 'upper back'], [DB], [B, S], { goals: ['core', 'strength', 'endurance'] }),
    ['Pick up a heavy weight in each hand with a flat back.', 'Walk slowly with your shoulders back and your steps short.', 'Put them down the way you picked them up.'], 'Clear the floor first. Put the weights down before your grip fails.', time(2, 30, 60), ['Walk tall. Short steps.', 'Shoulders back.'], walk([2, 4])],
  ['pallof-press', 'Band press-out', 'Teaches your trunk to resist twisting', main('core', 2, ['abdominals'], ['band'], [], { ...core, easier: ['dead-bug'] }),
    ['Fix a band at chest height and stand with your {side} side towards it.', 'Hold it at your chest with both hands, then press straight out.', 'Pause without letting it turn you, and bring it back.'], 'Check the band for tears. Stand closer if you get pulled round.', time(2, 30, 30, true), ['Press out, pause, and back.', 'Don\'t let it turn you.'],
    sweep(4, k => side({ arms: [mix(24, 86, k), mix(140, 88, k)] }))],
  ['superman', 'Superman', 'Strengthens the whole back of your body', main('core', 1, ['back', 'glutes'], ['mat'], [B, N, S], { goals: ['core', 'strength'], easier: ['bird-dog'] }),
    ['Lie face down with your arms stretched out in front.', 'Lift your arms, chest and legs a little off the floor.', 'Hold for two seconds, then lower.'], 'A small lift is enough. Stop if your lower back pinches.', time(2, 30, 45), ['Lift, hold, and lower.', 'Look at the floor.'],
    between(4, side({ hip: [-3, -9], lean: 89, arms: [87, 88], legs: { t: -88, s: -88, toe: [-14, 4] } }), side({ hip: [-3, -9], lean: 78, neck: 82, arms: [100, 102], legs: { t: -98, s: -100, toe: [-15, 1] } }))],
  ['heel-tap', 'Lying heel tap', 'Gentle core control, one foot at a time', main('core', 1, ['abdominals'], ['mat'], [B], { ...core, harder: ['dead-bug'] }),
    ['Lie on your back with your knees over your hips.', 'Lower one heel to tap the floor, keeping your lower back still.', 'Bring it back and change legs.'], 'Tap less far if your back lifts off the floor.', time(2, 30, 30), ['Tap one heel, and change.', 'Lower back still.'],
    round(4, lying({ legs: { t: 176, s: 88 } }), lying({ legs: { at: [48, -8], toe: [13, -7] }, farLeg: { t: 176, s: 88 } }), lying({ legs: { t: 176, s: 88 } }), lying({ farLeg: { at: [48, -8], toe: [13, -7] }, legs: { t: 176, s: 88 } }))],
  // Power
  ['broad-jump', 'Broad jump', 'Jump forward and land softly', main('power', 3, ['glutes', 'quads', 'calves'], [], LEGS, { goals: ['power'], easier: ['squat-jump'] }),
    ['Stand with your feet hip-width apart and swing your arms back as you dip.', 'Jump forward, swinging your arms through.', 'Land softly on both feet with bent knees. Walk back and reset.'], 'Jump on a floor that doesn\'t slip. Stop when your landings get loud.', time(2, 25, 90), ['Swing and jump. Land softly.', 'Reset every time.'],
    round(5, side({ hip: [-22, -90.5], legs: { at: [-22, -6] } }), side({ hip: [-42, -62], lean: 42, arms: [-60, -50], legs: { at: [-22, -6] } }), side({ hip: [4, -104], lean: 14, arms: [130, 140], legs: { t: -6, s: -30 } }), side({ hip: [2, -58], lean: 36, arms: [60, 80], legs: { at: [28, -6] } }), side({ hip: [28, -90.5], legs: { at: [28, -6] } }), side({ hip: [3, -90], legs: { at: [18, -6] }, farLeg: { at: [-14, -8] } }))],
  // Warm-up and mobility
  ['shoulder-pass-through', 'Band shoulder pass', 'Opens your chest and shoulders before pressing', move(['shoulders', 'chest'], [S], { equipment: ['band'] }),
    ['Hold a band in front of you with your hands wide and arms straight.', 'Lift it over your head and down behind you.', 'Come back the same way.'], 'Take a wider grip if your shoulders pinch or your elbows bend.', time(1, 30, 20), ['Slowly over, and back.', 'Arms straight. Ribs down.'],
    round(6, ...[0, 0.17, 0.33, 0.5, 0.67, 0.83, 1, 0.83, 0.67, 0.5, 0.33, 0.17].map(k => side({ arms: [mix(20, 312, k), mix(20, 312, k)] })))],
  ['scapular-push-up', 'Shoulder blade push-up', 'Wakes up the muscles that steady your shoulders', move(['shoulders', 'upper back'], [S], { equipment: ['mat'], harder: ['high-plank'] }),
    ['Get onto your hands and knees, or into a high plank, with straight arms.', 'Let your chest sink between your shoulder blades.', 'Push the floor away until they spread apart.'], 'Keep your elbows straight. It\'s a small movement.', time(1, 30, 20), ['Sink, and push away.', 'Elbows straight.'], between(3, plank({ up: 19 }), plank({ up: 15.5 }))],
  ['hip-circle', 'Standing hip circles', 'Loosens your hips and lower back', move(['hips'], []),
    ['Stand with your feet apart and your hands on your hips.', 'Make slow, wide circles with your hips.', 'Change direction halfway.'], 'Keep the circles comfortable.', time(1, 30, 15), ['Slow, wide circles.', 'Now the other way.'],
    round(4, ...Array.from({ length: 8 }, (_, i) => { const a = i * Math.PI / 4; return front({ x: 6 * Math.cos(a), hipY: -87 + 1.5 * Math.sin(a), lean: -5 * Math.cos(a), feet: [17, 17], l: [48, -44] }); }))],
  ['inchworm', 'Inchworm', 'Warms up your hamstrings, shoulders and trunk at once', move(['hamstrings', 'shoulders', 'abdominals'], [S, B], { goals: ['mobility', 'core'], level: 2, easier: ['high-plank'] }),
    ['Stand tall, then fold forward and put your hands on the floor.', 'Walk your hands out to a high plank.', 'Walk them back and stand up slowly.'], 'Bend your knees as much as you need. Stand up slowly if you get dizzy.', time(1, 40, 20), ['Fold, walk out, and walk back.', 'Strong plank. Bend your knees if you need to.'],
    round(6, side({ hip: [-60, -90.5], legs: { at: [-60, -6] } }), side({ hip: [-66, -86], lean: 142, arms: { to: [-22, -2] }, legs: { at: [-60, -6] } }), side({ hip: [-40, -72], lean: 122, arms: { to: [22, -2] }, legs: { at: [-60, -8], toe: [12, 7] } }), straight({ ankle: [-60, -11], arms: { to: [71, -2] } }), side({ hip: [-40, -72], lean: 122, arms: { to: [22, -2] }, legs: { at: [-60, -8], toe: [12, 7] } }), side({ hip: [-66, -86], lean: 142, arms: { to: [-22, -2] }, legs: { at: [-60, -6] } }))],
  ['deep-squat-hold', 'Deep squat hold', 'Time at the bottom, to open your hips and ankles', move(['hips', 'ankles', 'adductors'], [K, H], { easier: ['ankle-rock'] }),
    ['Squat as low as you can with your heels down.', 'Put your elbows inside your knees and press them out gently.', 'Hold, and shift slowly from side to side.'], 'Hold a door frame, or put a book under your heels, if you tip back.', time(1, 30, 20), ['Sit low, and breathe.', 'Heels down. Chest up.'],
    still(side({ hip: [-26, -36], lean: 24, arms: [48, 140] }), side({ hip: [-24, -32], lean: 21, arms: [50, 142] }))],
  ['hip-switch', 'Seated hip switch', 'Turns both hips in and out', move(['hips'], [H, K], { equipment: ['mat'], easier: ['hip-circle'] }),
    ['Sit with your feet wide, your knees bent and your hands behind you.', 'Let both knees fall slowly to one side.', 'Bring them up and over to the other side.'], 'Go only as far as your knees are comfortable.', time(1, 40, 20), ['Knees to one side, then the other.', 'Slowly. Sit tall.'],
    (() => { const legs = (l, r) => ({ ...front({ hipY: -12, l: [22, 14] }), nearLeg: [[-46, -1], [-38, -5], l, [-9, -12], [0, -12], [0, -12], [9, -12], r, [38, -5], [46, -1]] }), up = legs([-26, -44], [26, -44]); return round(5, up, legs([-2, -16], [58, -12]), up, legs([-58, -12], [2, -16])); })()],
  ['rock-back', 'Kneeling rock back', 'Bends your hips with your back kept flat', move(['hips', 'back'], [K], { equipment: ['mat'], harder: ['hip-hinge'] }),
    ['Get onto your hands and knees with a flat back.', 'Push your hips back towards your heels.', 'Stop before your back rounds, then come forward.'], 'Put a cushion under your knees if they hurt.', time(1, 30, 20), ['Hips back, and forward.', 'Flat back.'],
    sweep(4, k => { const a = mix(0, 36, k), r = a * Math.PI / 180; return quad({ hip: [-20 - 43 * Math.sin(r), -4 - 43 * Math.cos(r)], lean: mix(84, 80, k), legs: { ...KNEEL, t: a } }); })],
  ['open-book', 'Open book', 'Turns your upper back while your hips stay still', move(['upper back', 'chest'], [S], { equipment: ['mat'], harder: ['thread-rotation'] }),
    ['Lie on your side with your knees bent and your arms straight in front, your {side} arm on top.', 'Lift your top arm and open it behind you, following your hand with your eyes.', 'Come back slowly.'], 'Keep your knees together. Go only as far as is comfortable.', time(1, 30, 15, true), ['Open slowly, and close.', 'Knees stay together.'],
    sweep(6, k => onSide({ nearArm: [[50, -14], mix([42, -9], [52, -43], k), mix([34, -4], [60, -67], k)], farLeg: [[0, -12], [-32, -7], [-62, -6], [-72, -3]], nearLeg: [[0, -14], [-32, -10], [-62, -8], [-72, -5]] }))],
  ['side-reach', 'Standing side reach', 'Lengthens the sides of your body', move(['sides', 'lats'], []),
    ['Stand with your feet shoulder-width apart.', 'Reach one arm overhead and lean gently to the other side.', 'Come back through the middle and change sides.'], 'Lean straight to the side, not forward.', time(1, 30, 15), ['Reach over, and change sides.', 'Long and slow.'],
    round(6, front({ l: [40, -50] }), front({ lean: 16, l: [160, 188], r: [40, -50] }), front({ l: [40, -50] }), front({ lean: -16, r: [160, 188], l: [40, -50] }))],
  ['jumping-jack', 'Jumping jacks', 'Gets your heart going and your whole body warm', move(['calves', 'shoulders'], [F, K], { goals: ['endurance'], easier: ['march'] }),
    ['Stand with your feet together and your arms by your sides.', 'Jump your feet apart as you swing your arms overhead.', 'Jump back. Step instead of jumping to make it easier.'], 'Land softly. Step side to side if jumping hurts.', time(1, 30, 20), ['Out and in. Find a rhythm.', 'Soft landings.'],
    sweep(1.6, k => front({ hipY: mix(-90, -84, k), feet: [mix(11, 32, k), mix(11, 32, k)], l: [mix(10, 158, k), mix(8, 166, k)] }))],
  ['high-knees', 'High knees', 'A quicker march, to raise your heart rate', move(['hip flexors', 'calves'], [F, K, H], { goals: ['endurance'], level: 2, easier: ['march', 'jumping-jack'] }),
    ['Stand tall.', 'Run on the spot, lifting your knees to hip height.', 'Pump your arms and stay on the balls of your feet.'], 'March instead if jumping hurts.', time(1, 30, 30), ['Quick feet. Knees up.', 'Stand tall. Light feet.'],
    round(1, ...(() => { const a = side({ hip: [0, -92], arms: [-40, 40], far: [36, 120], legs: { t: 88, s: -6 }, farLeg: { at: [0, -8], toe: [13, 7] } }), b = side({ hip: [0, -95], arms: [0, 80], legs: { t: 40, s: -40 }, farLeg: { t: 20, s: -30 } }); return [a, b, swap(a), swap(b)]; })())],
  // Stretches
  ['forward-fold', 'Standing forward fold', 'Loosens your hamstrings and back', stretch(['hamstrings', 'back'], [], [B]),
    ['Stand with your feet hip-width apart and your knees soft.', 'Fold forward from your hips and let your head hang.', 'Hold, and stand up slowly.'], 'Bend your knees more if your back pulls. Stand up slowly.', time(1, 30, 20), ['Fold, and let your head hang.', 'Soft knees.'],
    sweep(7, k => side({ hip: [mix(0, -10, k), mix(-90.5, -87, k)], lean: mix(4, 132, k), arms: [mix(4, 10, k), mix(10, 40, k)] }))],
  ['butterfly-stretch', 'Butterfly stretch', 'Loosens your inner thighs', stretch(['adductors', 'hips'], ['mat'], [K, H]),
    ['Sit tall with the soles of your feet together.', 'Hold your ankles and let your knees sink.', 'Lean forward a little, with a long back.'], 'Don\'t push your knees down. Let them drop by themselves.', time(1, 30, 20), ['Sit tall, and let your knees sink.', 'Breathe and relax.'],
    between(6, ...[-26, -12].map(y => ({ ...front({ hipY: -12, l: [14, -26] }), nearLeg: [[-3, -2], [-6, -6], [-46, y], [-9, -12], [0, -12], [0, -12], [9, -12], [46, y], [6, -6], [3, -2]] })))],
  ['lying-figure-four', 'Lying glute stretch', 'Loosens your glutes with your back supported', stretch(['glutes', 'hips'], ['mat'], [K, H], { harder: ['figure-four-stretch'] }),
    ['Lie on your back and rest your {side} ankle on your other knee.', 'Hold behind your other thigh and pull it towards you.', 'Keep your head and shoulders down.'], 'Stop if you feel it in your knee and not in your hip.', time(1, 30, 15, true), ['Pull gently, and breathe.', 'Relax your shoulders.'],
    between(6, ...[158, 186].map(t => { const far = lying({ arms: { to: [-2, -26] }, legs: { t, s: 84 } }), k = far.nearLeg[1]; return { ...far, farLeg: far.nearLeg, nearLeg: [[0, -9], [k[0] + 14, k[1] + 12], [k[0] - 2, k[1] + 3], [k[0] - 9, k[1] - 6]] }; }))],
  ['lying-hamstring-stretch', 'Lying hamstring stretch', 'Loosens the back of your thigh without rounding your back', stretch(['hamstrings'], ['band', 'mat'], []),
    ['Lie on your back and loop a band or towel around your {side} foot.', 'Lift that leg until you feel a stretch, with your knee almost straight.', 'Hold, with your other leg on the floor.'], 'Pull gently. Bend your knee if it tingles.', time(1, 30, 15, true), ['Lift your leg, and hold.', 'Other leg heavy.'],
    sweep(7, k => lying({ arms: [mix(112, 130, k), mix(118, 136, k)], legs: { t: mix(118, 164, k), s: mix(118, 164, k) }, farLeg: { t: 88, s: 91 } }))],
  ['soleus-stretch', 'Bent-knee calf stretch', 'Reaches the deeper calf muscle that limits your ankle', stretch(['calves'], [], [F], { easier: ['calf-stretch'] }),
    ['Stand facing a wall, with your {side} foot behind the other.', 'Bend both knees, keeping your back heel down.', 'Lean in until you feel it low in your calf.'], 'Ease off if the front of your ankle pinches.', time(1, 30, 15, true), ['Bend your back knee, heel down.', 'Lean in a little.'],
    props(between(6, ...[0, 1].map(k => side({ hip: [mix(-10, -4, k), mix(-78, -70, k)], lean: 8, arms: { to: [50, -124] }, legs: { at: [-32, -6] }, farLeg: { at: [8, -6] } }))), wall(54))],
  ['kneeling-lat-stretch', 'Kneeling lat stretch', 'Loosens the sides of your back, for reaching overhead', stretch(['lats', 'upper back'], ['chair', 'mat'], [S, K], { easier: ['childs-pose'] }),
    ['Kneel in front of a chair with your elbows or hands on the seat.', 'Push your hips back and let your chest sink.', 'Hold, and breathe into your sides.'], 'Stop if your shoulders pinch.', time(1, 30, 20), ['Let your chest sink.', 'Breathe into your sides.'],
    props(between(6, side({ hip: [-34, -47], lean: 78, arms: [86, 86], legs: KNEEL }), side({ hip: [-34, -47], lean: 95, neck: 108, arms: [96, 96], legs: KNEEL })), [[52, 0], [52, -44], [92, -44], [92, 0]])],
  ['cross-body-stretch', 'Cross-body shoulder stretch', 'Loosens the back of your shoulder', stretch(['shoulders', 'upper back'], [], [S]),
    ['Bring your {side} arm straight across your chest.', 'Hold it above the elbow with your other hand and pull gently.', 'Keep that shoulder down.'], 'Hold your upper arm, not your elbow.', time(1, 20, 15, true), ['Pull gently across.', 'Shoulder down.'],
    between(5, front({ l: [18, -168], r: [-74, -78] }), front({ l: [24, -172], r: [-86, -88] }))],
  ['triceps-stretch', 'Overhead triceps stretch', 'Loosens the back of your arm and your side', stretch(['triceps', 'lats'], [], [S, N]),
    ['Lift your {side} arm and let your hand drop behind your head.', 'Hold that elbow with your other hand and pull it gently back.', 'Stand tall, and hold.'], 'Don\'t push your head forward.', time(1, 20, 15, true), ['Pull your elbow gently.', 'Ribs down. Breathe.'],
    between(5, front({ l: [150, -102], r: [164, -16] }), front({ l: [156, -106], r: [174, -20] }))],
  ['neck-stretch', 'Side neck stretch', 'Eases the tops of your shoulders', stretch(['neck'], [], [N]),
    ['Stand or sit tall.', 'Tip your ear slowly towards one shoulder.', 'Hold for a few breaths, then change sides.'], 'Don\'t pull on your head. Stop if you feel dizzy or your arm tingles.', time(1, 40, 15), ['Ear to one shoulder, and hold.', 'Change sides.'],
    round(8, ...[0, 9, 9, 0, -9, -9].map(x => ({ ...front({}), head: [x, -159 + Math.abs(x) / 4] })))],
  ['cobra-stretch', 'Cobra stretch', 'Opens the front of your body after sitting', stretch(['abdominals', 'hip flexors'], ['mat'], [B, S]),
    ['Lie face down with your hands under your shoulders.', 'Push your chest up, leaving your hips on the floor.', 'Hold, with your shoulders away from your ears.'], 'Stay low on your elbows if your lower back pinches.', time(1, 20, 20), ['Lift your chest, hips down.', 'Shoulders down. Breathe.'],
    between(6, side({ hip: [0, -8], lean: 84, arms: { to: [38, -1] }, legs: { t: -88, s: -88, toe: [-14, 4] } }), side({ hip: [0, -8], lean: 48, neck: 24, arms: { to: [38, -1] }, legs: { t: -88, s: -88, toe: [-14, 4] } }))],
  ['seated-forward-fold', 'Seated forward fold', 'Loosens the whole back of your legs', stretch(['hamstrings', 'back'], ['mat'], [B], { easier: ['hamstring-stretch'] }),
    ['Sit with your legs straight in front of you.', 'Reach forward from your hips, with a long back.', 'Hold where you feel a gentle stretch.'], 'Bend your knees if your back rounds.', time(1, 30, 20), ['Reach forward, and hold.', 'Long back. Breathe.'],
    between(7, side({ hip: [-40, -9], lean: 6, arms: [44, 60], legs: { at: [44, -7], toe: [2, -14] } }), side({ hip: [-40, -9], lean: 48, arms: [62, 76], legs: { at: [44, -7], toe: [2, -14] } }))],
  ['knees-to-chest', 'Knees to chest', 'A gentle stretch for your lower back', stretch(['back', 'glutes'], ['mat'], []),
    ['Lie on your back.', 'Hug both knees towards your chest.', 'Hold, and rock gently if it feels good.'], 'Hold behind your thighs if your knees hurt.', time(1, 30, 15), ['Hug your knees in.', 'Relax your back.'],
    between(6, lying({ arms: [104, 122], legs: { t: 172, s: 76 } }), lying({ arms: [128, 142], legs: { t: 202, s: 92 } }))],
];

export { COACHED, GUIDED, STANCES };
