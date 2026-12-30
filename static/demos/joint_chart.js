/**
 * joint_chart.js
 * The angle of the joint that bends most in a demo, through one loop, with a
 * dot that follows the athlete.
 */
import { jointName } from './athlete.js';

const W = 300, H = 74, PAD = 9;

/** @param {{joint: string, angles: number[]}} turn - from jointOf() */
export function mountJointChart(root, { joint, angles }) {
  const low = Math.min(...angles), high = Math.max(...angles), last = angles.length - 1;
  const x = i => PAD + i / last * (W - 2 * PAD), y = a => PAD + (high - a) / (high - low) * (H - 2 * PAD);
  root.innerHTML = `
    <div class="joint-head"><h2>${jointName(joint)} angle</h2><strong class="tile-number">${Math.round(low)}°</strong></div>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${jointName(joint)} angle through one rep of the demo, between ${Math.round(low)} and ${Math.round(high)} degrees">
      <polyline class="joint-line" points="${angles.map((a, i) => `${x(i).toFixed(1)},${y(a).toFixed(1)}`).join(' ')}"/><circle class="joint-now" r="6"/></svg>`;
  const now = root.querySelector('.joint-now'), number = root.querySelector('.tile-number');
  /** @param {number} part - how far through the loop, 0 to 1 */
  return part => {
    const i = Math.min(last, part * last), a = Math.floor(i), angle = angles[a] + ((angles[a + 1] ?? angles[a]) - angles[a]) * (i - a);
    now.setAttribute('cx', x(i).toFixed(1));
    now.setAttribute('cy', y(angle).toFixed(1));
    const text = `${Math.round(angle)}°`;
    if (number.textContent !== text) number.textContent = text;
  };
}
