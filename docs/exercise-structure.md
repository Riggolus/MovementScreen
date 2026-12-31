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

## Reps or time, rest and tempo (built in v100)
`static/exercises/dose.js` puts these on an exercise from outside. The `dose` in an exercise's file is now only where to start. **For now it covers squats and the kettlebell swing.** Everything else works as before.

- **On the exercise's page**, people set the sets, reps or time, rest and (for squats) tempo. The app remembers it for each exercise.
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

## Order of work (?)
1. Notes on new exercises. **Built in v98**
2. Movement and variation format, on the squat family. **Built in v99**
3. Move reps, time, rest and tempo into the program, with today's numbers as the starting values. **Built in v100 for squats and swings**
4. Tempo coaching by voice, then checked by the camera. **Built in v101 for squats**
5. The other families: split squat and lunge, hinge, bridge, push-up, press, row
6. Rest by goal, then by heart rate

Saved workouts, published techniques and exercise ids have to keep working throughout.
