/**
 * voice.js
 * Spoken guidance, for when the phone is across the room. Uses the device's own
 * voice: the browser's, or Android's in the installed app, where the browser part has
 * none. Does nothing where speech isn't supported.
 */
const VOICE_KEY = 'ms_voice';
const synth = globalThis.speechSynthesis;
const android = globalThis.Capacitor?.Plugins?.Voice; // VoicePlugin.java

export const voiceSupported = !!(android || synth);
export function getVoiceOn() {
  try { return localStorage.getItem(VOICE_KEY) !== 'off'; } catch { return true; }
}
export function setVoiceOn(on) {
  localStorage.setItem(VOICE_KEY, on ? 'on' : 'off');
  if (!on) hush();
}

export function hush() {
  if (android) android.stop().catch(() => {}); else synth?.cancel();
}

/** Say something now, replacing anything still being said. */
export function say(text, volume = 1) {
  if (!voiceSupported || !getVoiceOn()) return;
  if (android) { android.speak({ text, volume }).catch(() => {}); return; }
  synth.cancel();
  const words = new SpeechSynthesisUtterance(text);
  words.lang = 'en';
  words.volume = volume;
  synth.speak(words);
}

/** Phones only allow speech after a tap, so call this from the Start button. */
export const primeVoice = () => say(' ', 0);

const SETTLE_MS = 700;   // ignore guidance that flickers
const REPEAT_MS = 6000;

/** Turns guidance that arrives every frame into occasional speech. */
export function createGuide(speak = say) {
  let text = null, since = 0, spokenAt = -Infinity;
  return {
    update(next, now) {
      if (next !== text) { text = next; since = now; spokenAt = -Infinity; }
      if (!text || now - since < SETTLE_MS || now - spokenAt < REPEAT_MS) return;
      spokenAt = now;
      speak(text);
    },
  };
}

const NUMBERS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'];
export const numberWord = n => NUMBERS[n] ?? `${n}`;

/** What to say as a rep is finished. `target` 0 means no set number. */
export function repCall(count, target) {
  const n = numberWord(count);
  return target && count === target - 1 ? `${n}. One more.` : n;
}
