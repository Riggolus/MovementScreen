# How exercises should be built (direction, not built yet)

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

## What changes in the library
**Become a tempo of their parent:** pause squat, tempo squat, pause split squat, pause glute bridge, tempo push-up, pause push-up, pause row. These 7 drafts wouldn't be exercises any more. "Slow mountain climber" only needs a new name.

**First family, the two-legged squat (?)**

| Variation | Load | Equipment |
|---|---|---|
| Squat | none | none |
| Goblet squat | front | dumbbell or kettlebell |
| Front squat | front | barbell |
| Dumbbell squat | sides | dumbbells |
| Back squat | back | barbell |
| Box squat | none, to a target | chair |
| Sumo squat | none, wide stance | none |
| Heel-elevated squat | none, heels raised | none |

**What can't simply be inherited (?)**
- **Form limits that depend on load.** A back squat leans further forward than a goblet squat, so a variation must be able to override a limit. The parent's recorded technique is a starting point, not proof for every variation.
- **Pain rules and level.** A barbell on the back loads the shoulders and spine differently.
- **Safety words and setup steps**, which differ by equipment.

## Tempo (?)
- Four numbers, in seconds: lowering, bottom, lifting, top. "Fast" is allowed for lifting.
- The camera already times each rep, so it could check tempo and cue it. How exact that is has to be tested.
- Holds and stretches have no tempo, only time.
- Findings could choose it. For example, a slower lowering phase for someone who loses position on the way down. The coach sets these rules.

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

## Order of work (?)
1. Notes on new exercises. **Built in v98**
2. Movement and variation format, tried on the squat family only. The app keeps receiving complete exercises, so nothing else has to change at first
3. Move reps, time, rest and tempo into the program, with today's numbers as the starting values
4. Tempo coaching by voice, then checked by the camera
5. The other families: split squat and lunge, hinge, bridge, push-up, press, row
6. Rest by goal, then by heart rate

Saved workouts, published techniques and exercise ids have to keep working throughout.
