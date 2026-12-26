/**
 * measured_card.js
 * How the unrated back tests are shown in results, history and reports.
 */
import { getSpine } from './baseline.js';
import { roundingHtml } from './rounding_card.js';

const deg = v => `${Math.round(v)}°`;
const NOTE = "This follows your outline, so clothing affects it. It isn't rated, because there isn't enough data yet to say what's normal. Compare it with your own earlier results.";

/** Within this many degrees, the tracking can't tell a bend from a straight line. */
const STRAIGHT = 5;
const sagText = v => (Math.abs(v) < STRAIGHT ? 'About level' : `${deg(Math.abs(v))} ${v > 0 ? 'low' : 'high'}`);
const sagChangeText = v => (Math.abs(v) < STRAIGHT ? 'Held steady' : `${v > 0 ? 'Dropped' : 'Lifted'} ${deg(Math.abs(v))}`);
const backChangeText = v => (Math.abs(v) < STRAIGHT ? 'Held steady' : `${v > 0 ? 'Rounded' : 'Sank'} ${deg(Math.abs(v))}`);
const secondsText = v => (v < 60 ? `${Math.round(v)} seconds` : `${Math.floor(Math.round(v) / 60)} min ${Math.round(v) % 60} s`);

const ROWS = {
  hinge: [
    ['hingeLean', 'Forward bend', deg, 'Of your trunk, from upright, on a typical rep'],
    ['hingeKneeBend', 'Knee bend', deg, 'A hinge uses a small bend. A large one is closer to a squat'],
  ],
  plank: [
    ['plankHold', 'Held for', secondsText, null],
    ['plankSag', 'Hips', sagText, 'Compared with a straight line from shoulder to ankle'],
    ['plankSagChange', 'Hips, start to end', sagChangeText, null],
    ['plankBackChange', 'Back shape, start to end', backChangeText, null],
  ],
  catcow: [
    ['catcowRange', 'Whole back movement', deg, 'From fully arched to fully rounded'],
    ['catcowLower', 'Lower back', deg, null],
    ['catcowUpper', 'Upper back', deg, null],
  ],
};

export function measuredHtml(data, invite = false) {
  const metrics = data.views?.[0]?.metrics ?? {};
  const rows = (ROWS[data.screen_type] ?? []).filter(([key]) => Number.isFinite(metrics[key]));
  const few = data.screen_type === 'catcow' && data.views[0].reps.length === 0
    ? '<p class="round-note">Your back moved too little to count reps, so this is the most it moved.</p>' : '';
  const perRep = data.screen_type === 'catcow' ? data.views[0].reps.map((_, i) => metrics[`catcowRep${i + 1}`]) : [];
  const repsLine = perRep.length > 1 && perRep.every(Number.isFinite)
    ? `<p class="round-reps">Whole back, ${perRep.map((v, i) => `rep ${i + 1}: ${deg(v)}`).join(', ')}</p>` : '';
  return `
    <div class="round-card">
      <h2>Measurements <span class="round-tag">Experimental</span></h2>
      <dl class="measured">${rows.map(([key, label, show, help]) => `<div><dt>${label}${help ? `<small>${help}</small>` : ''}</dt><dd>${show(metrics[key])}</dd></div>`).join('')}</dl>
      ${repsLine}${few}
      <p class="round-note">${data.screen_type === 'hinge' ? NOTE.slice(NOTE.indexOf("It isn't")) : NOTE}</p>
    </div>
    ${roundingHtml(data, invite && !getSpine())}`;
}
