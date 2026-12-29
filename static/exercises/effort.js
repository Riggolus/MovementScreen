/**
 * effort.js
 * The weight used and how hard it felt, asked once a workout is saved. Both can be
 * left out. They are kept with every set of the exercise, so they can differ by set later.
 */
const escape = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const WEIGHTS = ['dumbbell', 'kettlebell', 'barbell'];
export const MAX_KG = 500;
/** 1 to 4. How many more good reps they had left means the same to everyone, unlike a number out of ten. */
export const EFFORTS = [['Easy', '4 or more left'], ['Medium', '2 or 3 left'], ['Hard', '1 left'], ['All out', 'none left']];

export const asksWeight = exercise => exercise.planning.equipment.flat().some(e => WEIGHTS.includes(e));
export const asksEffort = exercise => exercise.planning.phase === 'main';
export const isLoad = v => typeof v === 'number' && Number.isFinite(v) && v > 0 && v <= MAX_KG;
export const isEffort = v => Number.isInteger(v) && v >= 1 && v <= EFFORTS.length;
export const loadText = kg => `${Math.round(kg * 100) / 100} kg`;
export const effortText = effort => `felt ${EFFORTS[effort - 1][0].toLowerCase()}`;

/** The record with these on every set of one exercise. null takes one away again. */
export function withFeel(record, exercise, { load, effort }) {
  const sets = record.sets.map(s => {
    if (s.exercise !== exercise) return s;
    const { load: _, effort: __, ...rest } = s;
    return { ...rest, ...(isLoad(load) && { load }), ...(isEffort(effort) && { effort }) };
  });
  return { ...record, sets };
}
/** @param {Object[]} earlier - newest first */
export const lastLoad = (earlier, exercise) => earlier.flatMap(r => r.sets).find(s => s.exercise === exercise && isLoad(s.load))?.load ?? null;

/** @param {(feel: {load: number|null, effort: number|null}) => Promise} save */
export function mountFeel(el, exercise, last, save) {
  const weight = asksWeight(exercise), effort = asksEffort(exercise), feel = { load: null, effort: null };
  if (!weight && !effort) return;
  el.innerHTML = `
    <div class="link-card feel">
      ${weight ? `<label class="feel-weight">Weight, kg<small>In total. For two dumbbells, add them together</small>
        <input type="number" inputmode="decimal" step="any" min="0" max="${MAX_KG}" /></label>
        ${last ? `<button type="button" class="guided-link" data-same>Same as last time: ${loadText(last)}</button>` : ''}` : ''}
      ${effort ? `<fieldset><legend>How hard was that?</legend><p class="data-note">${exercise.dose.reps ? 'Think of your last set: how many more good reps could you have done?' : 'Think of your last set.'}</p>
        <div class="ob-chip-row">${EFFORTS.map(([name, left], i) => `<button type="button" class="ob-chip" aria-pressed="false" data-effort="${i + 1}">${name}${exercise.dose.reps ? `<small>${left}</small>` : ''}</button>`).join('')}</div></fieldset>` : ''}
      <p class="data-status" role="status"></p>
    </div>`;
  const input = el.querySelector('input'), status = el.querySelector('.data-status'), chips = [...el.querySelectorAll('[data-effort]')];
  const store = async () => {
    try { await save({ ...feel }); status.textContent = 'Saved.'; } catch { status.textContent = 'This could not be saved.'; }
  };
  const setLoad = () => {
    const load = input.value === '' ? null : Number(input.value);
    if (input.validity.badInput || (load !== null && !isLoad(load))) { status.textContent = `Enter a weight up to ${MAX_KG} kg, or leave it empty.`; return; }
    feel.load = load;
    store();
  };
  input?.addEventListener('change', setLoad);
  el.querySelector('[data-same]')?.addEventListener('click', () => { input.value = last; setLoad(); });
  chips.forEach(b => b.addEventListener('click', () => {
    const chosen = Number(b.dataset.effort);
    feel.effort = feel.effort === chosen ? null : chosen; // a second tap takes it back
    chips.forEach(c => { const on = Number(c.dataset.effort) === feel.effort; c.classList.toggle('active', on); c.setAttribute('aria-pressed', on); });
    store();
  }));
}
