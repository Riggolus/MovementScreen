/**
 * me_view.js
 * The user's athlete, which they can change, and the way to their body
 * measurements and settings.
 */
import { CHOICES, drawAthlete, getLook, setLook } from '../demos/athlete.js';
import { overheadFront } from '../demos/scenes.js';
import { icon } from '../icons.js';
import { heart } from '../watch/heart.js';

const PARTS = [...new Set(Object.values(CHOICES).map(c => c.part))];
const isColour = v => v[0] === '#';
const spoken = key => key.replace(/^./, c => c.toUpperCase());

/** The picture and its choices. onChange is called after each one. */
export function mountAthlete(root, onChange = () => {}) {
  root.innerHTML = `
    <div class="tile is-sun me-picture"><svg viewBox="-60 -186 120 196" role="img" aria-label="Your athlete"></svg></div>
    <div class="unit-switch me-parts" role="group" aria-label="What to change">${PARTS.map(p => `<button type="button" data-part="${p}">${p}</button>`).join('')}</div>
    <div class="me-choices">${Object.entries(CHOICES).map(([key, { part, title, options }]) => `
      <fieldset data-of="${part}"><legend>${title}</legend><div>${Object.entries(options).map(([name, v]) => (isColour(v)
        ? `<button type="button" class="swatch" style="--c:${v}" data-choice="${key}" data-name="${name}" aria-label="${spoken(name)}"></button>`
        : `<button type="button" class="ob-chip" data-choice="${key}" data-name="${name}">${v}</button>`)).join('')}</div></fieldset>`).join('')}
      <button type="button" class="guided-link" data-surprise>Surprise me</button>
    </div>`;
  const showPart = part => {
    root.querySelectorAll('[data-part]').forEach(b => b.setAttribute('aria-pressed', b.dataset.part === part));
    root.querySelectorAll('[data-of]').forEach(f => { f.hidden = f.dataset.of !== part; });
  };
  root.querySelectorAll('[data-part]').forEach(b => b.addEventListener('click', () => showPart(b.dataset.part)));
  showPart(PARTS[0]);
  const svg = root.querySelector('svg');
  const show = () => {
    const look = getLook();
    svg.innerHTML = drawAthlete(overheadFront(0));
    root.querySelectorAll('[data-choice]').forEach(b => { const on = look[b.dataset.choice] === b.dataset.name; b.setAttribute('aria-pressed', on); b.classList.toggle('active', on); });
  };
  root.querySelectorAll('[data-choice]').forEach(b => b.addEventListener('click', () => { setLook({ [b.dataset.choice]: b.dataset.name }); show(); onChange(); }));
  root.querySelector('[data-surprise]').addEventListener('click', () => {
    setLook(Object.fromEntries(Object.entries(CHOICES).map(([key, { options }]) => [key, Object.keys(options)[Math.floor(Math.random() * Object.keys(options).length)]])));
    show(); onChange();
  });
  show();
}

/** @param {{body: Function, settings: Function}} on */
export function mountMe(root, on) {
  root.innerHTML = `
    <div class="guided">
      <h1>Your athlete</h1>
      <p class="guided-lead">They show you every exercise. Make them look how you like.</p>
      <div data-athlete></div>
      <button type="button" class="exercise-row" data-body><span class="row-icon">${icon('ruler', 24)}</span><span><strong>Body measurements</strong><small>Makes your results fit your build</small></span>${icon('chevronRight', 18)}</button>
      ${heart.available ? `<div class="exercise-row is-info"><span class="row-icon">${icon('heart', 24)}</span><span role="status"><strong>Watch</strong><small data-watch></small></span></div>` : ''}
      <button type="button" class="exercise-row" data-settings><span class="row-icon">${icon('settings', 24)}</span><span><strong>Settings</strong><small>Profile, tests, backup and reminders</small></span>${icon('chevronRight', 18)}</button>
    </div>`;
  mountAthlete(root.querySelector('[data-athlete]'));
  const watch = root.querySelector('[data-watch]');
  if (watch) {
    const show = () => {
      if (!watch.isConnected) { clearInterval(timer); return; }
      const text = !heart.connected ? 'Not sending. Open MovementScreen on your watch and tap Start' : heart.now ? `Heart rate ${heart.now}` : 'Connected. Finding your pulse';
      if (watch.textContent !== text) watch.textContent = text;
    };
    const timer = setInterval(show, 1000);
    show();
  }
  root.querySelector('[data-body]').addEventListener('click', on.body);
  root.querySelector('[data-settings]').addEventListener('click', on.settings);
}
