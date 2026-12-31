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
- The app builds. On an emulated phone it installed, opened and connected to Android's voice.
- **The camera, speech and first screen have not been seen working on Android.** The emulator was overloaded, and its web view crashed before the first screen loaded. Overload is the likely cause, but a problem in the app isn't ruled out.
- In desktop Chromium the app's files loaded without errors, with stand-ins for Android and the server.
- The connection to the real server is untested.
- JavaScript tests: 213 pass, 2 fail. Both are in `effort.test.js` and fail without these changes too: they expect kilograms, and fail on a computer set to US units.

## Next steps
1. **Try the APK on a real phone.** Does the camera show a picture? Is the coaching heard? Does admin sign-in work?
2. **Fix saving files in the Android app.** "Save a backup" and the exports use a browser download, which probably does nothing there, though the app says it worked. See `download()` in `static/data/data_panel.js`. Until then, keep anything important on the website.
3. **Heart rate test.** A small watch app that sends live heart rate to the phone, saved with each set and rest. This shows whether the readings are good enough to build on.
4. Then the rest of the watch plan below.

If the first screen never appears on the phone, connect it by USB and open `chrome://inspect` in Chrome on the laptop to see the errors.

## The watch plan
| Order | Idea | Notes |
|---|---|---|
| 1 | Heart rate and recovery | How far it drops in each rest, and the same workout compared over time. Later, rests that adapt: they are a fixed length now |
| 2 | Watch as display and remote | Rep count, rest timer, heart rate, and a vibration for form cues. A small camera preview only while placing the phone, not during a set |
| 3 | Speed and power | An experiment. The camera gives the start, end and distance of each rep, and the watch's motion sensor fills in the detail |

**Limits to remember**
- Wrist heart rate lags in short sets, and gripping a weight can upset it. Trust the recovery trend more than the peak. Make no medical claims.
- The watch only helps with speed when the wrist moves with the weight, as in goblet squats and presses.
- The goblet squat speed trial (`static/speed/`) gives average speed only, because the camera sees too few pictures a second for peaks.

**What it needs**
- Samsung: a Galaxy Watch 4 or newer, as older ones don't run Wear OS. The watch app is a separate APK, with the same app ID and signing key as the phone app.
- Apple Watch: later. It needs an iPhone app too, and there isn't one.

**Still to answer:** which Galaxy Watch is it?

## Building the APK on a laptop
Needs Node, JDK 17 (the project's Gradle 8.2.1 doesn't run on Java 21) and the Android SDK with platform 34. Android Studio can install the SDK.

1. `git fetch origin`, then `git checkout claude/serene-galileo-yb7e3d`
2. `npm ci`
3. `npm run cap:sync`
4. In `android/`, run `./gradlew assembleDebug` (`gradlew.bat assembleDebug` on Windows)
5. The APK is `android/app/build/outputs/apk/debug/app-debug.apk`

Run the tests with `node --experimental-detect-module --test tests/js/*.test.js`. `npm test` failed on Node 22, because it passes a folder.

### Signing key
Android only installs an update signed with the same key as before. Otherwise the app has to be uninstalled first, **which deletes its data**.

The first APK was signed with `movementscreen-test-signing.keystore`, sent in the chat. Before building, save it as `.android/debug.keystore` in your home folder. If a file is already there, keep a copy: other Android projects may use it. **Never commit the key: this repo is public.** It is only for testing, so a Play Store release needs its own.

## Installing
- **Phone:** open the APK and allow the install.
- **Watch, for testing:** turn on Developer options and Wireless debugging on the watch, then install from the laptop with `adb` over the same Wi-Fi.
- **Both, more easily:** Play Store internal testing, for up to 100 invited testers. A developer account costs $25 once. No public release is needed.

## Carrying on with Claude Code
Open the repo on this branch and say: "Read `docs/android-and-watch.md` and continue from the next steps." Add how the phone test went and which watch it is.
