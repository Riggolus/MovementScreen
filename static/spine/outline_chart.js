/**
 * outline_chart.js
 * Back outlines on top of each other, as if standing upright and facing right.
 */
// First three slots of a palette checked for colour blindness
export const OUTLINE = {
  stand: { name: 'Standing',  color: '#257de0' },
  flat:  { name: 'Flat back', color: '#f47230' },
  round: { name: 'Rounded',   color: '#00b894' },
};

/** @param {{key: string, points: {u: number, d: number}[]}[]} outlines */
export function outlineChart(outlines) {
  const all = outlines.flatMap(o => o.points.map(p => p.d));
  const middle = (Math.max(...all) + Math.min(...all)) / 2, W = 300, H = 250, scale = 240;
  const x = d => W / 2 + (middle - d) * scale, y = u => H - 5 - (u - 0.1) * scale * 1.1;
  return `
    <svg class="outline-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Outlines of your back compared: ${outlines.map(o => OUTLINE[o.key].name.toLowerCase()).join(', ')}">
      ${outlines.map(o => `<polyline fill="none" stroke="${OUTLINE[o.key].color}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" points="${o.points.map(p => `${x(p.d).toFixed(1)},${y(p.u).toFixed(1)}`).join(' ')}"/>`).join('')}
      <text x="4" y="16">Shoulders</text><text x="4" y="${H - 8}">Hips</text>
      <text x="${W - 4}" y="${H / 2}" text-anchor="end">Front</text><text x="4" y="${H / 2}">Behind</text>
    </svg>
    <div class="outline-legend">${outlines.map(o => `<span><i style="background:${OUTLINE[o.key].color}"></i>${OUTLINE[o.key].name}</span>`).join('')}</div>`;
}
