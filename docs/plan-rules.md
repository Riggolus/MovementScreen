# Plan rules and plan format (draft 6, now built)

How the app turns screening results, goals, time, equipment and skill level into a workout plan.
The rules are built and tested in `static/plans/`, and the app shows them under **My plan**. See sample-plans.md for examples. Change anything you disagree with; the **Decide** notes are where your judgement matters most.

**Where each rule comes from**

| Mark | Meaning |
|---|---|
| **R** | Research paper, opened and read (at least in part). See Sources |
| **S** | Standard guidance (NSCA/CSCS, ACSM, ACE), but taken from summaries and study guides. Check against your own CSCS text |
| **C** | My suggestion. No source, so it needs your judgement most |

## 1. How a plan is chosen

1. **Safety.** Apply section 2. This can stop the plan.
2. **Filter.** Remove exercises that load a painful area, need missing equipment, or are above the person's level.
3. **Focus.** Pick at most two findings to work on (section 4).
4. **Fill the session** slot by slot, for the time available (section 5). Focus findings decide which exercise wins a slot. Goals break ties.
5. **Set the dose** from goal and level (section 6).
6. **Order it** (section 5).
7. **Explain it.** Every exercise carries a reason the person can read.

The same answers always give the same plan.

## 2. Safety rules

| # | If | Then | From |
|---|---|---|---|
| S1 | Chest pain, fainting or dizziness, unusual breathlessness, or known heart, metabolic or kidney disease without clearance | No plan. Advise seeing a doctor first | S |
| S2 | Pain in an area | Leave out every exercise that loads it (section 3) | C |
| S3 | Pain "Other", or two or more painful areas | No strength work. Suggest a professional | C |
| S4 | Pain during a set | Stop that exercise for the session, and leave it out until they say it is pain-free | R, C |
| S5 | Back Rounding in Hinge, moderate or severe | **Blocked:** row, Romanian deadlift, single-leg deadlift and swing, until a hinge is rated mild or better | Coach |
| S6 | Hips Low in Plank, moderate or severe | **Blocked:** full push-up. Knee push-up instead, until the plank is rated mild or better | Coach |
| S7 | Back Arching Overhead, moderate or severe | **Blocked:** overhead press, until it is rated mild or better | Coach's rule, applied here by me |
| S8 | A form problem that isn't about posture, such as depth or uneven sides | **Strongly advised** not to progress, with the reason. The person can choose to go on | Coach |
| S9 | S5 to S7, but the camera wasn't confident | Strong advice, and a request to repeat the screen, rather than a block | C |

- The plan is fitness advice. It never names a condition or claims to treat or prevent injury. Reviews don't support using movement screen scores to predict injury, so the app shouldn't suggest it (S).
- PAR-Q+ is the usual questionnaire for S1. Check its terms of use before copying its wording into a paid app.

## 3. Exercise classification

Patterns follow ACE's five (bend-and-lift, single-leg, push, pull, rotation) (S). I split hinge from squat and added accessory, core, power, mobility and stretch (C). This table is made from the exercise files.

**Camera:** *coached* counts reps and corrects form. *Timed* gives a demo, a timer and voice prompts, and doesn't check form. All 38 are approved by a certified coach.

### Warm-up and mobility

| Exercise | Level | Camera | Equipment | Leave out with pain in | Easier | Harder |
|---|---|---|---|---|---|---|
| March on the spot | 1 | timed | – | Foot or ankle, Hip | – | – |
| Arm circles | 1 | timed | – | Shoulder | – | – |
| Cat-cow | 1 | timed | mat | Lower back | – | – |
| Ankle rock | 1 | timed | mat | Foot or ankle, Knee | – | – |
| Leg swings | 1 | timed | – | Hip | – | – |
| Lunge with rotation | 2 | timed | mat | Knee, Hip, Shoulder | upper back rotation | – |
| Upper back rotation | 1 | timed | mat | Upper back or neck, Shoulder | – | lunge with rotation |
| Wall slide | 1 | timed | – | Shoulder | – | – |

### Squat

| Exercise | Level | Camera | Equipment | Leave out with pain in | Easier | Harder |
|---|---|---|---|---|---|---|
| Bodyweight squat | 1 | coached | – | Knee, Hip, Lower back, Foot or ankle | – | split squat, goblet squat, squat jump, side to side lunge |
| Goblet squat | 2 | coached | dumbbell or kettlebell | Knee, Hip, Lower back, Foot or ankle | bodyweight squat | – |

### Single-leg

| Exercise | Level | Camera | Equipment | Leave out with pain in | Easier | Harder |
|---|---|---|---|---|---|---|
| Split squat | 2 | coached | – | Knee, Hip, Foot or ankle | bodyweight squat | single-leg deadlift |
| Side to side lunge | 2 | timed | – | Knee, Hip | bodyweight squat | – |
| Single-leg deadlift | 2 | coached | – | Lower back, Hip, Foot or ankle | hip hinge, split squat | – |

### Hinge

| Exercise | Level | Camera | Equipment | Leave out with pain in | Easier | Harder |
|---|---|---|---|---|---|---|
| Hip hinge | 1 | coached | – | Lower back | – | single-arm bent-over row, romanian deadlift, single-leg deadlift |
| Glute bridge | 1 | coached | mat | Lower back | – | – |
| Romanian deadlift | 2 | coached | dumbbell or kettlebell or barbell | Lower back | hip hinge | single-leg deadlift, kettlebell swing |

### Push

| Exercise | Level | Camera | Equipment | Leave out with pain in | Easier | Harder |
|---|---|---|---|---|---|---|
| Push-up | 2 | coached | mat | Shoulder, Lower back | knee push-up, forearm plank | – |
| Knee push-up | 1 | coached | mat | Shoulder, Lower back | dead bug | push-up |
| Overhead press | 2 | coached | dumbbell or kettlebell | Shoulder, Upper back or neck, Lower back | wall slide | – |

### Pull

| Exercise | Level | Camera | Equipment | Leave out with pain in | Easier | Harder |
|---|---|---|---|---|---|---|
| Single-arm bent-over row | 2 | coached | dumbbell or kettlebell | Lower back, Shoulder, Upper back or neck | hip hinge, band row | – |
| Band row | 1 | timed | band | Shoulder | – | single-arm bent-over row |

### Accessory

| Exercise | Level | Camera | Equipment | Leave out with pain in | Easier | Harder |
|---|---|---|---|---|---|---|
| Sideways band walk | 1 | timed | band | Hip, Knee | – | – |
| Calf raise | 1 | timed | – | Foot or ankle | – | ankle hops |

### Core

| Exercise | Level | Camera | Equipment | Leave out with pain in | Easier | Harder |
|---|---|---|---|---|---|---|
| Forearm plank | 1 | coached | mat | Lower back, Shoulder | dead bug | push-up, side plank |
| Side plank | 2 | coached | mat | Shoulder, Lower back | forearm plank | – |
| Dead bug | 1 | timed | mat | Lower back, Hip | – | forearm plank |
| Bird dog | 1 | timed | mat | Lower back, Shoulder | – | – |

### Power

| Exercise | Level | Camera | Equipment | Leave out with pain in | Easier | Harder |
|---|---|---|---|---|---|---|
| Ankle hops | 2 | timed | – | Foot or ankle, Knee, Hip, Lower back | calf raise | squat jump |
| Squat jump | 2 | timed | – | Foot or ankle, Knee, Hip, Lower back | bodyweight squat | skater hops |
| Skater hops | 3 | timed | – | Foot or ankle, Knee, Hip, Lower back | squat jump, side to side lunge | – |
| Kettlebell swing | 3 | timed | kettlebell | Foot or ankle, Knee, Lower back, Hip, Shoulder, Upper back or neck | romanian deadlift | – |

### Stretch

| Exercise | Level | Camera | Equipment | Leave out with pain in | Easier | Harder |
|---|---|---|---|---|---|---|
| Kneeling hip flexor stretch | 1 | coached | mat | Knee, Hip | – | – |
| Calf stretch | 1 | timed | – | Foot or ankle | – | – |
| Hamstring stretch | 1 | timed | – | Lower back | – | – |
| Seated glute stretch | 1 | timed | chair | Hip, Knee | – | – |
| Standing quad stretch | 1 | timed | – | Knee | – | – |
| Doorway chest stretch | 1 | timed | – | Shoulder | – | – |
| Child's pose | 1 | timed | mat | Knee, Shoulder | – | – |

### One exercise, several uses

The groups above are only the usual home of each exercise. **What it trains depends on load, effort and volume**, so the plan picks a use first and then sets the dose. (Coach's decision)

| Exercise | Used for | Load, as it feels | Dose | Rest |
|---|---|---|---|---|
| Kettlebell swing | Power | Heavy but fast, stop while every rep is still sharp | 2 to 4 sets of 5 to 8 | 90 to 120 s |
| | Conditioning | Light to moderate, breathing hard | 3 to 6 rounds of 20 to 40 s | 20 to 40 s |
| Squat jump, skater hop | Power | Bodyweight, full effort | 2 to 3 sets of 3 to 6 | 60 to 120 s |
| Ankle hops | Power, or a warm-up for jumping | Bodyweight, easy | 1 to 2 sets of 10 to 15 s | 45 to 60 s |
| Goblet squat, Romanian deadlift, press, rows | Strength | About 2 reps left at the end | 2 to 3 sets of 6 to 12 | 60 to 120 s |
| | Muscular endurance | Light, 2 to 4 reps left | 2 to 3 sets of 12 to 20 | 30 to 45 s |

- The doses are mine, for you to adjust (C). For swings, 12 minutes with 16 kg averaged about 165 beats a minute in one study, and hip power rose with load from 8 to 16 kg in another, so both uses are real (S).
- **Feel** comes from one question after a set: "How many more could you have done?" It also guides progression (section 6).
- The use decides the slot. Power goes early, while fresh. Conditioning goes after the main exercises.
- Safety follows the exercise, not the use. A light swing still needs a sound hinge and the same pain exclusions.
- Jumps are not used for conditioning, because landings get worse with fatigue (C).

### Power rules

| Rule | From |
|---|---|
| Never for beginners, or with pain in the foot, ankle, knee, hip or lower back. Swings also stop for the shoulder and upper back | C |
| Unlock squat jumps and skater hops only after a coached squat with no "knees in" and at least 80% good reps. Unlock swings after the Romanian deadlift | S for landing control first, C for the bar |
| When used for power: straight after the warm-up, while fresh, with full rests | S |
| At most two power exercises a session, and 48 hours before the next. Sources range from 24 to 72 hours | C for two, S for the rest |
| Keep landings low. Advice for beginners ranges from about 25 to 100 a session. The first sets here are about 10 squat jumps, or about 15 to 25 skater hops | S, C for the counts |
| Ankle hops are quick, so 2 sets of 15 s can pass 60 landings. Don't pair them with another jump | C |

### Skill level

| Level | Resistance training so far (S) | Can be given |
|---|---|---|
| 1 Beginner | under 2 months | Level 1. A level 2 exercise opens once its easier version passes the step-up test (section 6) |
| 2 Intermediate | 2 to 6 months | Levels 1 and 2 |
| 3 Advanced | a year or more | Everything. Skater hops and kettlebell swings are the only level 3 exercises |

The usual bands leave 6 to 12 months undefined. I treat it as intermediate (C).

### New exercises in plans (built in v107)

An exercise can be in a plan as soon as the coach has approved it under **New exercises**. The tables above list only the first 40.

- **Safety follows:** S5 also holds back every loaded, staggered and one-leg hinge and the bent-over row. S6 holds back full planks that move, such as close and decline push-ups, renegade rows, shoulder taps and mountain climbers. S7, and a short overhead reach, hold back every overhead press. Broad jumps have to be earned like the other jumps. A test checks that no new exercise is missed (C for the longer lists).
- **Never the same movement twice in a session:** variations of one squat or deadlift count as the same, and so do two lunges.
- **People stay with what they know.** An exercise they did recently is preferred over a new one at the same level (C).
- **Findings:** the new ones come after those already listed. Box squats and deep squat holds for depth, clamshells, reverse lunges and step-ups for knees moving in, side leg raises for hips, Pallof presses for side bending, knee planks for short planks, and open books for overhead reach (C).
- **Drills between sets** still use only the ones in the approved list.

## 4. Findings to exercises

**Need** is what the exercise should train. **Now** is in the library, best first. **Gap** is what the library lacks.

### Lower body

| Finding in the app | Need | Now | Gap | From |
|---|---|---|---|---|
| Knee Valgus (left, right) | Glute and hip strength, knee control | 1 Glute bridge 2 Band walk 3 Split squat, same side first 4 Single-leg deadlift 5 Squat with the "knees out" cue | – | R, mixed: seven of ten studies in one review saw less valgus after 2 to 10 weeks |
| Reduced Squat Depth | Control at the bottom, hip and ankle movement | 1 Ankle rock 2 Goblet squat, or squat as low as comfortable 3 Side to side lunge 4 Seated glute stretch | Box squat | R |
| Excessive Forward Trunk Lean | Trunk and hip extensor strength | 1 Goblet squat 2 Plank or dead bug 3 Romanian deadlift 4 Ankle rock | Wall squat | R, C |
| Heel Rise, Restricted Dorsiflexion | Calf length, ankle movement | 1 Ankle rock 2 Calf stretch 3 Calf raise | – | R: stretching adds only about 2 to 3 degrees |
| Hip Lateral Shift, Pelvic Tilt (drop) | Hip abductors, even strength | 1 Side plank 2 Band walk 3 Single-leg deadlift 4 Split squat, weaker side first | – | R |
| Lateral Trunk Flexion | Side trunk strength | 1 Side plank 2 Split squat | Suitcase carry | C |
| Bilateral asymmetry (hips or shins) | One side at a time | 1 Split squat 2 Single-leg deadlift | – | R, C |

### Trunk and back

| Finding in the app | Need | Now | Gap | From |
|---|---|---|---|---|
| Back Rounding in Hinge | Hinge skill before load | 1 Hip hinge 2 Bird dog 3 Glute bridge. *Blocks loaded and single-leg hinges, rows and swings (S5)* | Hinge with a stick | C |
| Shallow Hip Hinge | Hinge skill, hamstring length | 1 Hip hinge 2 Hamstring stretch 3 Romanian deadlift | – | C |
| Short Plank Hold | Trunk endurance | 1 Dead bug 2 Plank, short sets | – | C |
| Hips Low in Plank | Trunk control | 1 Dead bug 2 Bird dog 3 Plank, shorter holds. *Blocks the full push-up (S6)* | – | C |
| Hips High in Plank | Plank skill | 1 Plank with the "hips down" cue | – | C |
| Limited Back Movement | Easy movement, both ways | 1 Cat-cow 2 Child's pose | – | C. The app calls this rating provisional |

### Shoulders

| Finding in the app | Need | Now | Gap | From |
|---|---|---|---|---|
| Shoulder Reach Limited, Shoulder Reach Uneven | Overhead movement, upper back extension | 1 Wall slide 2 Upper back rotation 3 Child's pose 4 Lunge with rotation. *Holds back the overhead press until mild or better* | – | S. Trials are small and in people with shoulder pain |
| Back Arching Overhead | Trunk control with arms up | 1 Dead bug 2 Wall slide 3 Plank. *Blocks the overhead press (S7)* | – | C |

### Findings that don't choose an exercise

Foot Pronation, Foot Supination, Shoulder Tilt, Head Forward Posture, Upper Trunk Flexion, Spinal Segmental Curvature, Bent Elbows Overhead and all walking findings. They're still shown, and the plan says plainly that it doesn't target them. One camera measures them less surely, or I have no good exercise link for them. (C)

**Decide:** do any of these belong in the plan? Upper Trunk Flexion is the one I nearly included, with upper back rotation, rows and the chest stretch.

### Choosing the focus

| Rule | From |
|---|---|
| Points per finding: severe 3, moderate 2, mild 1 | C |
| Low-confidence findings score half. "Not assessable" scores nothing | C |
| The same finding in two movements adds 1 | C |
| Work on the highest first, and at most two at once. The squat paper says to fix one deficit at a time, worst first | R, C |
| Ties: the one in both the squat and split squat, then the most recent | C |
| Findings older than 8 weeks are ignored, with a suggestion to screen again | C |
| No findings: a balanced session led by goals | C |
| A finding never removes the rest of the session. It only decides which exercise wins a slot, and which gets the extra set | C |

## 5. Building the session

### Slots by time

Times use the app's own timing for the current exercises, including rests and moving between exercises.

| Time | Warm-up | Main | Core | Stretch | Comes to |
|---|---|---|---|---|---|
| 10 min | 2 | 2 | 1, one set | – | 9 min |
| 15 min | 2 | 2 | 1 | 1 | 13 min |
| 25 min | 4 | 4, with a third set for the focus | 1 | 1 | about 21 min before the third set (estimate) |
| 40 min | 4 | 5, with a third set for the focus | 2 | 1 to 2 | to be measured |
| 60 min | 5 | 7 | 2 | 3 | about 60 min with a full gym |
| 75 min | 5 | 8 | 3 | 3 | about 75 min |
| 90 min | 6 | 9 | 3 | 4 | about 90 min |

- **An hour or longer** adds a second push, pull and hip exercise, and more leg work if it's a different movement. Main exercises can go up to 4 sets from level 2. When the goal is strength, time left over goes to longer rests, up to 120 s (C).
- **Nothing is padded.** When too little fits, the plan is shorter and says so. With only a mat, a beginner's hour comes to about 35 minutes.
- **Warm-up:** raise, then mobilise, then practise the pattern coming next. NSCA advice is 5 to 10 minutes of general warm-up (S). The current one is about 5, so for short sessions this is a compromise.
- **Main slots fill in this order:** legs (squat or split squat), hinge or glutes, push, pull (C). Two leg exercises only at 25 minutes or more, or when the focus asks for it.
- **Fit:** a plan may run up to 2 minutes over the time asked for. Past that, drop a set from the exercise furthest from the focus, never the warm-up (C).
- **A slot nothing fits** stays empty. The time goes to another set, and the plan says why.

### Supersets, trisets and correctives

People choose: **when it helps** (default), **only correctives while I rest**, or **one exercise at a time**.

| | Rule | From |
|---|---|---|
| **When the goal calls for it** | From level 2. Strength or power: pairs. Endurance or conditioning: up to three in turn, from 25 minutes. Other goals: correctives only | C |
| **What goes together** | Exercises that share no muscles, such as push with pull or legs with push | R: exercises for opposing muscles kept or raised the reps, and ones for the same muscles lowered the work done |
| **Heavy leg and hip work** | With a strength goal, weighted squats and hinges keep their own full rests | R, mixed: supersets matched ordinary sets overall, but in one 2024 trial they held back maximal strength a little |
| **Lower back** | Never two that load it in turn, such as a row and a Romanian deadlift | C |
| **Power and core** | Power is never in a superset. Core only takes turns with core, so it stays where the person wants it | C |
| **Changing over** | 30 s for strength, 15 s for endurance. The full rest comes after each round. The first time, 40 s to explain the exercise | C |
| **Correctives in the rest** | A finding the plan works on gets an easy drill between the sets of an exercise it helps. At most two a session, for every level. At least 20 s of rest is left after it | C |
| **The drill is in the plan already** | The two take turns instead, such as squats and glute bridges when the knees move in | C |
| **Only active drills** | No held stretches between sets | R: holding stretches between sets lowered performance |
| **During the workout** | If the camera sees the same form fault on at least two reps and a third of the set, the next rest gets a drill for it. Not in a superset, or where a drill is planned already | C |

| Finding | Drill, best first | Goes with |
|---|---|---|
| Knees move in | Band walk, glute bridge | Squats, single-leg |
| Squat stops high, heels come up, stiff ankles, leaning forward | Ankle rock | Squats, single-leg |
| Leaning forward, no leg exercise today | Dead bug | Push, pull |
| Hips shift or drop | Band walk | Squats, single-leg, hinges |
| Back rounds in the hinge | Bird dog, cat-cow | Legs, hinges, push |
| Shallow hinge | Leg swings | Hinges, legs |
| Short plank, hips low in the plank | Dead bug, bird dog | Push, pull |
| Back moves little | Cat-cow | Any |
| Short overhead reach, back arches overhead | Wall slide, upper back rotation, dead bug | Push, pull |

- **Band walks and glute bridges between squat sets are both good options (coach's decision).** They tire the glutes a little too, and I found no study of easy activation between sets that measured the knees.
- Drills can be skipped with a tap. They don't count as progress for that exercise.
- Exercises with two sides do one side in each rest, starting with the side that was flagged.

### Order in the session

1. Warm-up
2. Power, if the plan has any (S)
3. **Core, if they choose "core first"** (1 to 3 sets, 2 by default)
4. Skill work for the focus, while fresh (C)
5. Multi-joint main exercises, alternating legs with upper body, and push with pull (S)
6. Accessory
7. Conditioning, if the plan has any
8. Core, if not done already
9. Stretch

**Core first or last** is the user's setting, last by default. With "core first" they also choose how many sets come before the main exercises: 1, 2 or 3, with 2 as the default (coach's decision).
- Those sets stop short of the limit, so the trunk isn't tired before loaded squats, hinges or rows (C). I found no study that tests this directly
- They count as the session's core work. Any core slot left over stays at the end
- In a 10-minute session it drops to 1 set, to leave time for the main exercises (C)

As far as possible, keep standing exercises together, then floor exercises, so nobody keeps getting up and down (C).

## 6. Dose and progression

### Dose by goal

| Goal | Sets | Reps or time | Rest | Days a week | From |
|---|---|---|---|---|---|
| Learn and move well (default for beginners) | 2 | 8 to 12, slow | 45 to 60 s | 2 to 3 | S, C |
| Strength | 2 to 3 | 6 to 12, last two reps hard | 60 to 120 s | 2 to 3 | S, C |
| Endurance | 2 to 3 | 12 to 20, or 20 to 45 s | 30 s or less | 2 to 3 | S |
| Core | 2 to 3 | 15 to 45 s holds | 30 to 45 s | 2 to 3 | C |
| Power | 2 to 4 | 3 to 8 fast reps, or 15 to 25 s | 60 to 120 s | 1 to 3 | S, C |
| Conditioning | 3 to 6 rounds | 20 to 40 s | 20 to 40 s | 1 to 3 | C |
| Mobility | 2 | 10 to 30 s holds, 60 s in total for each muscle | 15 s | 2 to 3, daily is best | S |

The ACSM's 2026 update, as reported, advises training every major muscle group at least twice a week, with loads around 80% of maximum for strength. **Bodyweight exercises can't reach that load for most trained people**, so the app shouldn't promise big strength gains from this library.

### Moving up and down

The app counts good reps itself, so progress can depend on form as well as reps.

| | Rule | From |
|---|---|---|
| **Step up** | One or two reps past the target felt possible, with at least 80% good reps, in two sessions running | ACSM 2009 for the reps, S for two sessions, C for 80% |
| Posture faults | A rounded back or sagging hips on more than one rep holds progress, even above 80% | Coach's rule, number mine |
| How, bodyweight | More reps, then another set, then the harder exercise | C |
| How, weights | 2 to 10% more. If the next weight is too big a jump, add reps first | ACSM 2009. A trial in trained people found adding reps works about as well |
| **Stay** | Anything in between | C |
| **Step down** | Under half the reps are good, or the set isn't finished, in two sessions running | C |
| How | Fewer reps, then the easier exercise | C |
| **One side weaker** | Start with it, and match its reps on the other side | C |
| **Screen again** | After 4 weeks. Drop the focus if the finding is gone | C |

**What research says about this bar:** the ACSM's 2009 position stand supports adding 2 to 10% once someone can do one or two reps over the target. Waiting for two sessions is the "2-for-2" convention. It is cautious, and I found no trial that tests it. **I found no research for 80% good reps, or any other form percentage.** It stays as a starting value, to be adjusted from real use.

## 7. Plan format

The phone sends only this. No name, no account, no dates, no video. `history` holds up to three recent sessions of each camera-coached exercise, newest first. `spare` is the answer to "How many more could you have done?", or null until the app asks.

```json
{
  "format": 1,
  "findings": [
    {"code": "knee_valgus", "side": "right", "severity": "moderate", "confidence": "high", "seen_in": ["squat"], "age_days": 2},
    {"code": "short_plank_hold", "side": null, "severity": "mild", "confidence": "high", "seen_in": ["plank"], "age_days": 2}
  ],
  "pain": [],
  "health_ok": true,
  "goals": ["strength"],
  "minutes": 15,
  "days_per_week": 3,
  "session": 1,
  "equipment": ["mat"],
  "level": 1,
  "core_first": true,
  "core_first_sets": 2,
  "pairs": "auto",
  "history": [
    {"exercise": "squat", "recent": [{"sets": 2, "target": 12, "done": 12, "good_share": 0.9, "faults": {}, "spare": null}, {"sets": 2, "target": 12, "done": 12, "good_share": 0.9, "faults": {}, "spare": null}]}
  ]
}
```

It gets back:

```json
{
  "format": 1,
  "rules_version": "draft-6",
  "status": "ok",
  "session": 1,
  "focus": [
    {"code": "knee_valgus", "side": "right"},
    {"code": "short_plank_hold", "side": null}
  ],
  "minutes": 15,
  "days_per_week": 3,
  "rescreen_after_days": 28,
  "items": [
    {"exercise": "march", "version": 3, "role": "warm-up", "use": "mobility", "sets": 1, "rest_s": 20, "seconds": 40, "reason": "Gets you warm."},
    {"exercise": "hip-hinge", "version": 3, "role": "warm-up", "use": "mobility", "sets": 1, "rest_s": 20, "reps": 8, "reason": "Practises the movement before you load it."},
    {"exercise": "dead-bug", "version": 1, "role": "core", "use": "core", "sets": 2, "rest_s": 30, "seconds": 30, "effort": "Stop while you still have some left. Your main exercises come next.", "reason": "Your plank was shorter than most, so this builds the strength for it."},
    {"exercise": "split-squat", "version": 3, "role": "main", "use": "learn", "sets": 3, "rest_s": 45, "reps": 8, "views": ["anterior", "lateral", "anterior"], "first_side": "right", "reason": "Your right knee moved inward, so this trains each leg on its own."},
    {"exercise": "glute-bridge", "version": 3, "role": "main", "use": "learn", "sets": 2, "rest_s": 45, "reps": 12, "reason": "Your right knee moved inward, so this strengthens the glutes that help control it."},
    {"exercise": "hip-flexor-stretch", "version": 4, "role": "stretch", "use": "mobility", "sets": 1, "rest_s": 15, "seconds": 30, "reason": "Loosens muscles you just worked."}
  ],
  "left_out": [
    {"slot": "push", "name": "Push", "reason": "There is no time for this today. It is in your other session."},
    {"slot": "pull", "name": "Pull", "reason": "There is no time for this today. It is in your other session."}
  ],
  "advice": [],
  "not_targeted": []
}
```

- `status` can also be `see_professional` (S1, S3), `nothing_fits` or `invalid`, each with a message or a list of problems instead of items.
- The app asks about health and pain before every session, and never saves those answers. The other answers are kept on the device.
- Findings the person turned off or marked as wrong are left out of the request.
- Saving the plan with its `rules_version` means we can always tell which rules produced it.

### Choices made while building (C)

- **Two sessions take turns.** Short sessions can't cover the whole body, so session 1 starts with legs and hips, and session 2 with push and pull. `session` says which one to make.
- **Goals swap work, not add time.** Under 25 minutes, power or conditioning takes the place of one main exercise. A core or mobility goal swaps one main exercise for extra core or stretching.
- **Shorter to fit:** first fewer sets, then spare warm-up drills and stretches, then single sets, then whole exercises.
- **Each step up is earned at the current target**, over two sessions, so nobody jumps twice after one good day.
- **Timed exercises keep their length.** Their voice prompts depend on it, so a plan changes only their sets and rest.
- **A blocked exercise stays blocked** until a newer screen is mild or better, however old the first one is.

**Not built yet:** asking how many more reps they could have done, matching the weaker side's reps, and grouping floor exercises together.

## 8. What the library covers now

**What each painful area leaves** (main, core and power exercises):

| Pain in | Left | Count |
|---|---|---|
| Foot or ankle | forearm plank, hip hinge, glute bridge, single-arm bent-over row, push-up, side plank, band row, dead bug, bird dog, sideways band walk, side to side lunge, romanian deadlift, knee push-up, overhead press | 14 of 23 |
| Knee | forearm plank, hip hinge, glute bridge, single-arm bent-over row, push-up, side plank, band row, dead bug, bird dog, calf raise, romanian deadlift, single-leg deadlift, knee push-up, overhead press | 14 of 23 |
| Hip | forearm plank, hip hinge, glute bridge, single-arm bent-over row, push-up, side plank, band row, bird dog, calf raise, romanian deadlift, knee push-up, overhead press | 12 of 23 |
| Lower back | split squat, band row, sideways band walk, calf raise, side to side lunge | 5 of 23 |
| Upper back or neck | bodyweight squat, forearm plank, hip hinge, glute bridge, split squat, push-up, side plank, band row, dead bug, bird dog, sideways band walk, calf raise, side to side lunge, ankle hops, squat jump, skater hops, goblet squat, romanian deadlift, single-leg deadlift, knee push-up | 20 of 23 |
| Shoulder | bodyweight squat, hip hinge, glute bridge, split squat, dead bug, sideways band walk, calf raise, side to side lunge, ankle hops, squat jump, skater hops, goblet squat, romanian deadlift, single-leg deadlift | 14 of 23 |

**Closed since draft 1:** ankle movement, overhead reach, a push for beginners, a pull without weights, loaded squat and hinge, power, and stretches for the main muscle groups.

**Still thin**
- Lower back pain still leaves little trunk work, on purpose.
- There's no vertical pull (pull-up or pulldown) and no resisted rotation or carry.
- Band row, band walk and calf raise are timed, so the app can't yet progress them on form.

## 9. Decisions made

| Question | Decision |
|---|---|
| The 26 new exercises, levels and pain areas | Approved |
| Power rules | Fine, but an exercise's use depends on load and volume. See "One exercise, several uses" |
| Order of exercises for each finding | Fine for now |
| Core first | The user's choice, two sets by default |
| Poor hinge or plank form | Block when it's about posture, strongly advise otherwise |
| Drills between sets, and which finding gets which | Approved |
| New exercises in plans | Yes, once the coach has approved them |
| 80% good reps and two sessions | Keep, guided by research where there is any (section 6) |

## Sources

**Opened**
- Kushner, Myer and others, *The Back Squat Part 2: Targeted Training Techniques to Correct Functional Deficits*, Strength and Conditioning Journal (NSCA), 2015. https://pmc.ncbi.nlm.nih.gov/articles/PMC4725067. The sections on knees, trunk, hips, depth and feet were read as an automatic summary, not word for word. It gives no sets, reps or loads, by its own statement.
- Sahabuddin and others, *Hip- and ankle-focused exercise intervention on dynamic knee valgus: a systematic review*, PeerJ, 2021. https://pmc.ncbi.nlm.nih.gov/articles/PMC8265381/. About half the studies had a high risk of bias.

**Seen only as search summaries**
- Supersets against ordinary sets, review by Zhang and others, 2025: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12011898/
- Stretching between sets, search summary of several trials, including https://pubmed.ncbi.nlm.nih.gov/28641044/ and https://pubmed.ncbi.nlm.nih.gov/30688865/
- Calf stretching, review by Radford and others, 2006: https://pmc.ncbi.nlm.nih.gov/articles/PMC2465055
- ACSM resistance training update, 2026 (the page refused automated reading): https://acsm.org/resistance-training-guidelines-update-2026/
- ACSM stretching guidance: https://www.acsm.org/blog-detail/acsm-certified-blog/2021/03/18/stretching-and-flexibility-guidelines-update
- CSCS training status bands and exercise order (study guide): https://app.achievable.me/study/cscs/learn/program-design-for-resistance-training-needs-analysis-and-exercise-selection
- CSCS frequency and progression (study guide): https://app.achievable.me/study/cscs/learn/program-design-for-resistance-training-training-frequency-exercise-order-and-training-load-and-repetitions
- Plyometric volume and landing: https://us.humankinetics.com/blogs/excerpt/understand-the-fundamentals-of-plyometric-training and https://www.nasm.org/resource-center/blog/training/developing-power-in-everyday-athletes-with-plyometrics (search summaries only, not read in full)
- ACSM position stand, progression models, 2009: https://pubmed.ncbi.nlm.nih.gov/19204579/
- Adding reps or adding load, trial by Plotkin and others, 2022: https://peerj.com/articles/14142
- Oxygen cost of kettlebell swings: https://pubmed.ncbi.nlm.nih.gov/20300022/
- Kettlebell load and joint power in women (overhead swings): https://pubmed.ncbi.nlm.nih.gov/36548500/
- NSCA on warm-ups: https://www.nsca.com/education/articles/kinetic-select/introduction-to-dynamic-warm-up/
- ACE movement patterns: https://www.acefitness.org/resources/pros/expert-articles/5248/total-body-workout-for-beginners/
- Health screening before exercise: https://pmc.ncbi.nlm.nih.gov/articles/PMC7059860
- Shoulder reach trial, 2020: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7551755/
- Movement screens and injury prediction: https://bjsm.bmj.com/content/bjsports/51/23/1661.full.pdf

**Not available to me:** the NSCA *Essentials* textbook, and NSCA's *Foundations of Fitness Programming* guide, which needs a login. The rows marked S for training status, dose, order and progression should be checked against your copy.
