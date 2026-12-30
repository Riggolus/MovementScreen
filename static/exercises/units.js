/**
 * units.js
 * Weights are always kept in kg, so history, backups and the maths never mix. Pounds
 * are only for typing and reading.
 */
const KEY = 'ms_weight_unit', LB = 0.45359237;
export const UNITS = ['kg', 'lb'];

/** What they chose, or else what is usual where the phone is set up. */
export function getUnit() {
  try { const saved = localStorage.getItem(KEY); if (UNITS.includes(saved)) return saved; } catch { /* not saved */ }
  return globalThis.navigator?.language === 'en-US' ? 'lb' : 'kg';
}
export function setUnit(unit) { try { localStorage.setItem(KEY, unit); } catch { /* it lasts until they leave */ } }

export const toKg = (value, unit) => (unit === 'lb' ? value * LB : value);
/** Rounded enough that 45 lb still reads as 45 lb after being kept in kg. */
export const fromKg = (kg, unit) => Math.round((unit === 'lb' ? kg / LB : kg) * 100) / 100;
export const loadText = (kg, unit = getUnit()) => `${Math.round(fromKg(kg, unit) * 10) / 10} ${unit}`;

/** A small switch. onChange gets the new unit and the one before. */
export function unitSwitchHtml(unit) {
  return `<span class="unit-switch" role="group" aria-label="Unit of weight">${UNITS.map(u => `<button type="button" data-unit="${u}" aria-pressed="${u === unit}">${u}</button>`).join('')}</span>`;
}
export function onUnit(root, onChange) {
  root.querySelectorAll('[data-unit]').forEach(b => b.addEventListener('click', () => {
    const before = root.querySelector('[data-unit][aria-pressed=true]').dataset.unit, now = b.dataset.unit;
    if (now === before) return;
    setUnit(now);
    root.querySelectorAll('[data-unit]').forEach(x => x.setAttribute('aria-pressed', x.dataset.unit === now));
    onChange(now, before);
  }));
}
/** The same weight in the other unit, for a box that is already filled in. */
export const convert = (text, from, to) => (text === '' || !Number.isFinite(Number(text)) ? text : String(Math.round(fromKg(toKg(Number(text), from), to) * 10) / 10));
