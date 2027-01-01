# Android app and watch: where we are

Written 31 December 2026, to carry on from another computer. The work is on the branch `claude/serene-galileo-yb7e3d`, not yet merged into `main`.

## The goal
Pair MovementScreen with a watch, starting with a Samsung Galaxy Watch, for heart rate, recovery, and later speed and power. A web page can't connect to our own watch app directly, so the installed Android app comes first.

## Done (v94)
The Android project was already in the repo (Capacitor, in `android/`), but it couldn't use the camera or speak.

| What | Where |
|---|---|
| Asks for camera permission | `AndroidManifest.xml` |
| Speaks with Android's own voice, and starts it again if Android closes it | `VoicePlugin.java`, `static/voice.js` |
| Keeps the screen on while the app is open | `MainActivity.java` |
| Connects to `https://movementscreen.onrender.com`, and keeps copies for offline use | `static/server.js` |
| Sends admin requests through Android, because the server refuses them from other sites' pages | `static/server.js`, `static/reference/admin.js` |

The website works as before: it still uses its own address and the browser's voice.

## Checked, and not checked
- The app builds, and connects to Android's voice.
- On a real phone, v94 seems to work.
- On an emulator, v95 opens, and saves and restores a 3 MB backup. Going back without choosing a place is not counted as a backup.
- In desktop Chromium the app's files loaded without errors, with stand-ins for Android and the server.
- The connection to the real server is untested.
- JavaScript tests: all 218 pass on the laptop. In the phone session, 2 in `effort.test.js` failed because they expect kilograms.

## Next steps
1. ~~Try the APK on a real phone.~~ Done 31 December: v94 was installed and seems to work. Admin sign-in there hasn't been confirmed.
2. **Try saving files on the phone (v95).** Backups and exports now ask where to save them (`FilePlugin.java`, `static/data/save_file.js`). Save a backup, then restore it.
3. **Heart rate test: light sets looked plausible, kettlebell swings came late and unevenly.** The coach decided to carry on using it. The aim is to keep heart rate at a level that suits the person's goal, with rests that follow it. See `exercise-structure.md`. Exercise mode on the watch (`ExerciseClient` in Health Services), a counted pulse or a chest strap would show how far to trust it.
4. Then the rest of the watch plan below.

If the first screen never appears on the phone, connect it by USB and open `chrome://inspect` in Chrome on the laptop to see the errors.

## How the heart rate test works
| What | Where |
|---|---|
| Watch app: one screen with Start and Stop. Reads the sensor and sends it every second, also with the screen off. Stops by itself after 3 hours | `android/watch/` |
| Passes the watch's messages to the page | `WatchPlugin.java` |
| Corrects for the watch's clock, and works out each set's peak, how late it came, the fall after it, and the share of clear readings | `static/watch/heart.js` |
| Shows it live over the camera, in the results, in Progress and in backups | `exercise_view.js`, `history.js` |

- Every reading is saved with the workout as `heart`: seconds from the start, beats a minute, and Android's accuracy. Weak ones are kept for the test, but never counted.
- Both apps need the same ID and signing key, or Android drops the messages without an error.
- Checked: a whole workout with a simulated watch, and the watch app on an emulator with another sensor standing in. On 31 December it was installed on a Galaxy Watch 5 (Wear OS 6, Android 16) and a Z Fold5, and both showed the heart rate. Real workouts are described below.

## What the first workouts showed
31 December, Galaxy Watch 5 on the left wrist, 2 sets of squats, 2 of presses and 4 of rows, all fairly light.

- **The connection is reliable:** 601 readings, never more than 1.3 seconds apart, and only 4 not trusted.
- The rows had smooth climbs, like the others, so gripping didn't obviously upset it. The swings below did.
- **It shows an effort late.** The highest came 7 to 38 seconds after most sets. How much of that is the watch and how much the heart isn't known, as nothing else measured it.
- v96 counted the fall from the end of the set, so it was often wrong. From v97 it's counted from the peak, over 30 seconds. Then it fell 12 to 18 in all four rests that were long enough.
- With 60-second rests, the next set often starts too soon to measure the fall. **So rests that adapt to heart rate need more care than planned:** for the first half minute the number can still be rising.

## What the kettlebell swings showed
31 December, 6 sets of 20 seconds at 60 lb with 90 seconds of rest, as 3 workouts of 2 sets on v97. **The readings look late and uneven for swings.** The heart itself also takes time to respond, and nothing here separates the two.

- During every set it stayed between 84 and 104, averaging 90 to 98, which seems low for that work.
- The climb came late, and sometimes as a jump: 105 to 131 in about 4 seconds, about 35 seconds after the set ended.
- Six near-identical sets gave peaks from 97 to 135, and falls from none to 44.
- The watch still rated about 97% of the readings as good, **so its own rating doesn't show when it is wrong.** The smooth climbs in the light sets don't prove those were right either.
- Nothing else measured it, so the cause isn't known. Likely ones are the swinging arm and bent wrist, or the plain sensor not being meant for exercise.

## The watch plan
| Order | Idea | Notes |
|---|---|---|
| 1 | Heart rate and recovery | How far it drops in each rest, and the same workout compared over time. Later, rests that adapt: they are a fixed length now |
| 2 | Watch as display and remote | Rep count, rest timer, heart rate, and a vibration for form cues. A small camera preview only while placing the phone, not during a set |
| 3 | Speed and power | An experiment. The camera gives the start, end and distance of each rep, and the watch's motion sensor fills in the detail |

**Limits to remember**
- Wrist heart rate lags in short sets, and gripping a weight can upset it. Trust the recovery trend more than the peak. Make no medical claims.
- The watch only helps with speed when the wrist moves with the weight, as in goblet squats and presses.
- Measuring speed from the camera (`static/speed/`) gives average speed only, because the camera sees too few pictures a second for peaks.
- Since v102 everyone can switch it on for squats with a weight that are filmed from the side. Each set keeps the distance and time of every rep (`speed` in the workout record). Power is worked out from the weight when it is shown, so correcting the weight corrects the power. The admin's check against a slow-motion video is still there.

**What it needs**
- Samsung: a Galaxy Watch 4 or newer, as older ones don't run Wear OS. The watch app is a separate APK, with the same app ID and signing key as the phone app.
- Apple Watch: later. It needs an iPhone app too, and there isn't one.

**The watch:** a Galaxy Watch 5, which runs Wear OS, so it can run our app.

## Building the APK on a laptop
Needs Node, JDK 17 (the project's Gradle 8.2.1 doesn't run on Java 21) and the Android SDK with platform 34. Android Studio can install the SDK. If the build says "SDK location not found", set `ANDROID_HOME` to it.

1. `git fetch origin`, then `git checkout claude/serene-galileo-yb7e3d`
2. `npm ci`
3. `npm run cap:sync`
4. In `android/`, run `./gradlew assembleDebug` (`gradlew.bat assembleDebug` on Windows)
5. The APK is `android/app/build/outputs/apk/debug/app-debug.apk`, and the watch's is `android/watch/build/outputs/apk/debug/watch-debug.apk`

Run the tests with `node --experimental-detect-module --test tests/js/*.test.js`. `npm test` failed on Node 22, because it passes a folder.

### Signing key
Android only installs an update signed with the same key as before. Otherwise the app has to be uninstalled first, **which deletes its data**.

**Since v96, the phone and watch apps are signed with the laptop's own `.android/debug.keystore`.** Updates have to be built there, or with a copy of that key.

Before that, the first APK was signed with `movementscreen-test-signing.keystore`, sent in the chat. It's no longer needed. **Never commit the key: this repo is public.** It is only for testing, so a Play Store release needs its own.

## Installing
- **Phone:** open the APK and allow the install.
- **Watch, for testing:** turn on Developer options and Wireless debugging on the watch, then install from the laptop with `adb` over the same Wi-Fi.
- **Both, more easily:** Play Store internal testing, for up to 100 invited testers. A developer account costs $25 once. No public release is needed.

## Carrying on with Claude Code
Open the repo on this branch and say: "Read `docs/android-and-watch.md` and continue from the next steps." Add how the phone test went and which watch it is.

## Going back

Swiping back, or the back button, calls `goBack()` in `static/app.js` through `MainActivity`. It returns false on the first page, and then the app is put away without being closed. Anything that would stop a recording or lose work takes a second swipe within 3 seconds. In a browser the same function runs from the browser's own back button.
