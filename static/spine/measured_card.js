/**
 * measured_card.js
 * How the measurements of the back tests are shown in results, history and reports.
 */
import { getSpine } from './baseline.js';
import { roundingHtml } from './rounding_card.js';
import { BASIS } from './back_ratings.js';
import { backShapeHtml } from './back_shape.js';

const deg = v => `${Math.round(v)}°`;
const OUTLINE = 'This follows your outline, so clothing affects it. ';
const OLD_NOTE = 'It was recorded before this test had ratings.';
const NO_BASELINE = "It isn't rated without your back rounding, which needs a spine baseline and a clear view of your back.";

function noteHtml({ screen_type: screen, limits }) {
  const text = limits ? BASIS[screen].text : OLD_NOTE;
  const papers = limits ? ` Sources: ${BASIS[screen].papers.map(p => `<a href="${p.url}" target="_blank" rel="noopener">${p.text}</a>`).join(', ')}.` : '';
  return `<p class="round-note">${screen === 'catcow' ? OUTLINE : ''}${text}${papers}</p>`;
}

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
      ${data.views?.[0]?.spine ? '' : backShapeHtml(data.views?.[0]?.back_shapes)}
      <dl class="measured">${rows.map(([key, label, show, help]) => `<div><dt>${label}${help ? `<small>${help}</small>` : ''}</dt><dd>${show(metrics[key])}</dd></div>`).join('')}</dl>
      ${repsLine}${few}
      ${data.limits && data.worst_severity === 'measured' ? `<p class="round-note">${NO_BASELINE}</p>` : ''}
      ${noteHtml(data)}
    </div>
    ${roundingHtml(data, invite && !getSpine())}`;
}
