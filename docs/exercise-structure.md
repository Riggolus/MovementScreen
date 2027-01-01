# How exercises should be built

Set by the coach on 31 December 2026. **C** marks what the coach decided. **?** marks my suggestion, still to be agreed.

## The idea
An exercise shouldn't carry its own fixed reps, rest or speed. It says how to move. The program says how much, how fast and how long to rest, from the person's goals and screening findings. (C)

| Layer | Holds | Example |
|---|---|---|
| **Movement** | The root: joints, phases, form checks, coaching words, camera setup | Bilateral squat |
| **Variation** | Only what differs from its parent: where the load sits, the equipment, stance, support | Front-loaded, kettlebell, held at the chest |
| **Tempo** | Seconds down, at the bottom, up, and at the top | 3-2-1-0 |
| **Dose** | Reps or time, sets, rest | 3 sets of 8, rest until recovered |

The first two are the library. The last two are chosen for each person when a program is made.

## Decided (C)
- **No "slow" or "pause" exercises.** Tempo (lowering, holding, lifting) is part of the program.
- **Variations inherit from a parent.** Most two-legged squats are the same movement, with the load in front or behind, using a dumbbell, kettlebell or barbell.
- **Not everything has a parent.** Some movements stand alone.
- **Reps or time is a choice,** not a property of the exercise. A swing can be either.
- **Rest isn't fixed.** It follows the goal, and later heart rate, for people who train to a heart rate.

## The squat family (built in v99)
`parent` in an exercise says which one it's a variation of. Drafts in `scripts/drafts` hold only what differs, and the build fills in the rest, so the app still gets complete exercises.

| Variation of the bodyweight squat | Load | Differs in |
|---|---|---|
| Goblet squat | front | Words, equipment, phone setup |
| Barbell front squat | front | Words, equipment, pain areas, phone setup |
| Dumbbell squat | sides | Words, equipment, phone setup |
| Barbell back squat | back | Words, equipment, pain areas, phone setup |
| Squat to a chair | none | Words, equipment |
| Heels-up squat | none | Words. The check for heels lifting is left out |

- **The recorded technique is shared (C).** A variation is compared with the coach's squat until it has a published technique of its own. These squats are the same movement.
- **The wide (sumo) squat is its own movement (C),** with its own pattern. It has no parent, and only a demo and timer for now.
- **Dropped, as tempo replaces them (C):** pause squat, slow squat, pause split squat, glute bridge with a hold, slow push-up, pause push-up, single-arm row with a hold.
- Pain areas, level, safety words and setup are set for each variation.
- A test checks that a variation keeps its parent's rules, so the two can't drift apart.

## Categories within a pattern (C, built in v104)
Squats, hinges and bridges have the same categories. A staggered or single-leg exercise belongs under its pattern, but is judged in its own way, so it never uses the technique of one on both feet.

| Pattern | Both feet | Staggered | One leg |
|---|---|---|---|
| **Squat** | The squat family, wide squat | Split squats | One-leg sit to stand |
| **Hinge** | Soft-knee, traditional, sumo | Staggered deadlift | Single-leg deadlift |
| **Bridge** | Glute bridge, hip thrust | | One-leg and marching bridge |

**Lunges, step-ups, the side lunge and one-leg balance are patterns of their own (C),** without these categories. In a split squat the feet stay where they are, so it stays with the squats (?).

`planning.family` and `planning.stance` hold this. My plan doesn't use it: it still picks from the same groups as before.

## The hinge families (built in v103)
**In every hinge the hips travel back. In a squat they travel down (C).** But hinges aren't one movement: how much the knees bend, and how wide the feet are, makes them different patterns (C).

| Movement | Knees | Variations | Camera |
|---|---|---|---|
| **Soft-knee hinge** (hip hinge) | Stay almost still | Romanian and stiff-leg deadlift, bodyweight and barbell good morning | Checked from the side |
| **Traditional deadlift** (barbell) | Bend to reach the floor | Kettlebell and trap bar deadlift | Checked from the side, with limits of its own |
| **Sumo deadlift** | Bend outwards over wide feet | Kettlebell sumo deadlift | Demo and timer, or count your own reps |
| Kettlebell swing | Soft, and fast | | As before |

**What studies measured**

| | Knee bend | Trunk from upright | Source |
|---|---|---|---|
| Romanian, asked for 15° | 34° ± 13 | | Lee 2018, 21 men |
| Good morning | about 5° | no different from the deadlift | Schellenberg 2013, 13 people |
| Traditional, same men as above | 85° ± 12 | | Lee 2018 |
| Traditional, light | 103 to 108° | | Schellenberg 2013 |
| Traditional, start of a powerlifter's pull | about 55° | 58° ± 7, next to 41° ± 6 in their squat | Hales 2009. The knee angle is quoted from a review |

**Limits for the traditional deadlift (C, for now)** These are set just outside those averages. They were only tried on simulated people.

| Says | When |
|---|---|
| "Push your hips back more, and bend your knees less" | Knees bent over 115° |
| "Push your hips back, and let your chest come forward" | Trunk less than 44° from upright at the bottom |
| "Bend your knees more as you reach for the floor" | Knees bent under 45°, so it has become a Romanian |

The Romanian's own limit didn't change: over 50° is too much knee bend.

- **Sumo has camera checks since v105 (C), with care:** from the side the thighs point at the phone, and Escamilla (2000) found flat, two-dimensional measurements clearly off for the sumo. So the knees are compared with the feet from the front, and the limits are (?).
- **Big plates may hide the legs** from the side. Try the kettlebell deadlift first, then the barbell.
- **Tempo** can be set for the first two families on the exercise's page. My plan doesn't set one, as the tempos there were approved for squats.
- **Before any of these go into My plan,** they need adding to the ones held back when someone's back rounds in a hinge (rule S5 in plan-rules.md).
- **The stiff-leg deadlift is a movement of its own, strictly speaking, but counts as a Romanian variation (C).** Its one difference is a lower limit for the knees, 30° (?).
- **The trap bar deadlift is the same movement as the traditional one (C),** so it has the same limits. Studies did find somewhat more knee bend with it, so watch for "Hips going down, not back" being said too often.
- Glute bridges and hip thrusts lift the hips up, so they will be their own family.

Sources: [Lee 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6323186/), [Schellenberg 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3878967), [Hales 2009](https://journals.lww.com/nsca-jscr/fulltext/2009/12000/kinematic_analysis_of_the_powerlifting_style_squat.21.aspx), [review of deadlift variations](https://www.ksep-es.org/journal/view.php?number=1081), [Escamilla 2000](https://pubmed.ncbi.nlm.nih.gov/10912892/), [sumo and traditional compared, 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12148905/), [hips back or hips down](https://www.strongfirst.com/is-that-a-squat-or-a-hinge/). Escamilla, Hales and Schellenberg were read as summaries, not in full.

## Reps or time, rest and tempo (built in v100)
`static/exercises/dose.js` puts these on an exercise from outside. The `dose` in an exercise's file is now only where to start. **Since v105 sets, reps and rest can be changed for everything the camera counts.** Tempo is still only for squats and hinges with both feet down. Everything else works as before.

- **On the exercise's page**, people set the sets, reps or time, rest and (for squats and hinges) tempo. The app remembers it for each exercise.
- **Squats by time:** the camera counts as many as they do. A rep that has begun may be finished. These sets don't move a plan up or down, as they have no target.
- **Swings by reps:** the camera can't count them, so people count for themselves, tap **Set done**, and can correct the number afterwards. `by_reps` in a file allows this.
- **Tempo** is four numbers in seconds: lowering, bottom, lifting, top. The voice says it at the start of each set.
- **The camera checks tempo since v101** (`tempo.js`): the way down and the pause, not the way up. After a rushed rep it says "Slower on the way down" or "Pause longer at the bottom". Form cues come first, it's never said two reps running, and a rushed rep still counts as good form. It speaks up below about two thirds of the time asked for on the way down, or half the pause. **Those limits come from simulated people, so they need trying for real.**

**Tempo in My plan (approved by the coach, 31 December 2026)**

| When | Tempo |
|---|---|
| Learning, or strength | 3 s down, 1 s up |
| Knees move inward, or leaning too far forward | 3 s down, 2 s hold, 1 s up |
| Squat stops high | 1 s down, 2 s hold, 1 s up |
| Endurance, no such finding | none |

## Rest (?)
Each goal gives a shortest and longest rest. Heart rate can only move the rest between those two.

| Goal | What ends the rest |
|---|---|
| Strength and power | Time. Muscles can need longer than heart rate suggests |
| Endurance and conditioning | Heart rate back in the target range, within the limits |
| Learning a movement | Time, and when they feel ready |

- **Without a watch, or with unclear readings,** it falls back to time.
- The watch showed swings late and unevenly (see android-and-watch.md), so the longest and shortest rest matter.
- Heart rate zones need a maximum heart rate. A guess from age can be well off, so people should be able to enter their own.

## Loads, demos and camera checks (built in v105)
From the coach's notes on 29 drafts.

- **Every demo shows its weight,** and demos of weighted and standing exercises can be seen from the front, side and an angle. `demo.hold` and `demo.wide` in a draft do this (`static/demos/turn.js`).
- **A bar that rests on the back, shoulders or hips gets a close-up,** "Where the weight goes" (`guide.weight`).
- **Where the load is makes a variation (C).** Split squats, staggered and one-leg deadlifts come with a weight in both hands, on the same side or on the opposite side, and split squats also as goblet.
- **Alternating lunges and one leg at a time are different exercises (C).**
- **88 of the 112 drafts are checked by the camera,** in `scripts/drafts/camera-01.mjs`. Their limits are suggestions (?): they have only been tried on a simulated person who moves like the demo, and on simulated mistakes.
- **Some stay with a demo and timer:** walking lunge, farmer carry and broad jump leave the picture. Toe and calf raises, curl-up, superman and heel tap move too little, or lie too flat, to measure well. Turning lying down (open book), hip circles, shoulder pass-throughs, high knees and stretches are left for later.

## Order of work (?)
1. Notes on new exercises. **Built in v98**
2. Movement and variation format, on the squat family. **Built in v99**
3. Move reps, time, rest and tempo into the program, with today's numbers as the starting values. **Built in v100 for squats and swings**
4. Tempo coaching by voice, then checked by the camera. **Built in v101 for squats**
5. The other families: hinge (**built in v103**), then split squat and lunge, bridge, push-up, press, row
6. Rest by goal, then by heart rate

Saved workouts, published techniques and exercise ids have to keep working throughout.

## The coach's own movement as the demo (trial, v108)

Trial exercises: reverse lunge, push-up and bent-over row.

- **Recording:** five reps from each view the camera checks, then the other view for the demo only, by time. Exercises on the floor are only filmed from the side. A draft can be recorded before it's approved, and both go live in one step.
- **The demo:** `static/reference/demo_from.js` takes the best rep that starts and ends in the same place. Bone directions come from the recording, and limb lengths from the athlete. Planted hands and feet stay put, and the speed is the coach's.
- **Front view:** matched to the side view by how high each joint is. If they don't match, the drawn demo's widths are used.
- **Choosing:** the coach sees both demos and picks one. The choice is saved with the technique, in the `baselines` table.
- **Not yet:** holds and timed exercises, and demos with a chair, bench, bar or wall.
- **Not tested on a real person yet.** The checks use a simulated one who moves like the drawn demo.
