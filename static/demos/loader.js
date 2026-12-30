/**
 * loader.js
 * <athlete-loader>: the user's athlete exercising while something loads.
 *   kind="swing"            a kettlebell swing, for waits of unknown length
 *   kind="plates" done="2"  plates go on the bar as steps are finished, out of 4, then it goes up
 * It starts when added to the page and stops when removed. With less motion
 * asked for, it holds one position.
 */
import { drawAthlete, kettlebell, mix, unit } from './athlete.js';
import { hingeSide, overheadFront, ease } from './scenes.js';

export const STEPS = 4;
const SWING_S = 1.7;

function swing(t) {
  const k = ease((1 + Math.cos(t / SWING_S * 2 * Math.PI)) / 2), p = hingeSide(k), shoulder = p.trunk.at(-1), turn = mix(86, -34, k), a = turn * Math.PI / 180;
  const reach = d => [shoulder[0] + d * Math.sin(a), shoulder[1] + d * Math.cos(a)], arm = [shoulder, reach(28), reach(51)];
  return kettlebellUnder(p, arm, reach(60), turn);
}
function kettlebellUnder(p, arm, held, turn) {
  return drawAthlete({ ...p, farArm: arm, nearArm: arm }) + kettlebell(held, -turn);
}

/** Middle joint of an arm. `bend` picks which way it points. */
function elbowOf(a, b, bend) {
  const A = 29, B = 27, d = Math.min(Math.hypot(b[0] - a[0], b[1] - a[1]), A + B - 0.01), u = unit(a, b), along = (A * A - B * B + d * d) / (2 * d), off = Math.sqrt(Math.max(0, A * A - along * along)) * bend;
  return [a[0] + u[0] * along + u[1] * off, a[1] + u[1] * along - u[0] * off];
}
const PLATES = [['#f04e37', 25], ['#7a4fc9', 21], ['#2a78c4', 17], ['#1f8a70', 13]];
/** @param {number} on - plates on the bar, 0 to 4. @param {number} up - 0 at the shoulders, 1 overhead */
function plates(on, up) {
  const y = mix(-134, -192, up), arm = s => { const shoulder = [s * 17, -140], hand = [s * 27, y + 4]; return [shoulder, elbowOf(shoulder, hand, s * mix(1, -1, up)), hand]; };
  const discs = PLATES.map(([fill, half], i) => {
    const k = ease(on - i);
    return k ? [-1, 1].map(s => `<rect x="${(s * (59 + i * 8 + (1 - k) * 30) - 3.5).toFixed(1)}" y="${(y - half).toFixed(1)}" width="7" height="${2 * half}" rx="2.5" fill="${fill}" opacity="${k.toFixed(2)}"/>`).join('') : '';
  }).join('');
  return drawAthlete({ ...overheadFront(0), nearArm: [...arm(-1).reverse(), ...arm(1)] }) + `<path class="d-bar" d="M-94 ${y.toFixed(1)}H94"/>` + discs;
}
export const DRAW = { swing, plates };

if (globalThis.customElements && !customElements.get('athlete-loader')) {
  customElements.define('athlete-loader', class extends HTMLElement {
    connectedCallback() {
      const heavy = this.getAttribute('kind') === 'plates';
      this.innerHTML = `<svg viewBox="${heavy ? '-105 -224 210 234' : '-90 -176 190 188'}" aria-hidden="true"></svg>`;
      const svg = this.firstElementChild, still = matchMedia('(prefers-reduced-motion: reduce)').matches;
      let on = 0, up = 0, last = null;
      const draw = now => {
        const dt = last === null ? 0 : Math.max(0, Math.min(0.1, (now - last) / 1000));
        last = now;
        if (heavy) {
          on = still ? this.done : Math.min(this.done, on + dt * 4);
          up = on >= STEPS ? (still ? 1 : Math.min(1, up + dt * 3)) : 0;
          svg.innerHTML = plates(on, ease(up));
        } else svg.innerHTML = swing(still ? SWING_S / 2 : now / 1000);
        if (!still || heavy) this.frame = requestAnimationFrame(draw);
      };
      draw(performance.now());
    }
    disconnectedCallback() { cancelAnimationFrame(this.frame); }
    get done() { return Math.min(STEPS, Math.max(0, Number(this.getAttribute('done')) || 0)); }
    set done(steps) { this.setAttribute('done', steps); }
  });
}

/** What to show while waiting. */
export const loadingHtml = text => `<div class="loading" role="status"><athlete-loader kind="swing"></athlete-loader><p>${text}</p></div>`;
