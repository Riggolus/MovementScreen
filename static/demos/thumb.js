/**
 * thumb.js
 * A still of a demo, close up, for a row in a list.
 */
/** @returns {string} nothing for a scene without one clear pose */
export function thumbOf(scene) {
  if (!scene.pose) return '';
  const p = scene.pose(scene.still), flip = scene.around('').includes('scale(-1 1)') ? -1 : 1, points = [p.head, ...p.trunk, ...p.nearArm, ...p.farArm, ...p.nearLeg, ...p.farLeg];
  const xs = points.map(q => q[0] * flip), top = Math.min(...points.map(q => q[1])) - 23, left = Math.min(...xs) - 14, wide = Math.max(...xs) + 14 - left, size = Math.max(wide, 10 - top);
  return `<svg viewBox="${[left - (size - wide) / 2, 10 - size, size, size].map(v => v.toFixed(1)).join(' ')}" aria-hidden="true">${scene.draw(scene.still)}</svg>`;
}
