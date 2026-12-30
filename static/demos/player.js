/**
 * player.js
 * Plays a scene in a loop. It stops itself while off screen or removed, and
 * starts paused for people who ask their device for less motion.
 */
import { icon } from '../icons.js';

const VIEW_BOX = '-105 -205 210 243';

/** @param {(part: number) => void} [follow] - told how far through the loop it is, 0 to 1 */
export function playDemo(root, scene, description, follow) {
  root.classList.add('demo');
  root.innerHTML = `
    <svg class="demo-svg" viewBox="${VIEW_BOX}" role="img" aria-label="${description}"></svg>
    <p class="demo-label"></p>
    <button type="button" class="demo-toggle"></button>`;
  const [svg, label, button] = root.children;

  let time = 0, last = null, frame = 0, visible = false;
  let playing = !matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (!playing) time = scene.still;

  const draw = () => {
    svg.innerHTML = scene.draw(time);
    follow?.(time / scene.duration);
    const words = scene.label(time);
    if (label.textContent !== words) label.textContent = words;
  };
  const tick = now => {
    // Clamp so a stalled tab doesn't make the figure jump
    if (last !== null) time = (time + Math.min(100, now - last) / 1000) % scene.duration;
    last = now;
    draw();
    frame = requestAnimationFrame(tick);
  };
  const update = () => {
    cancelAnimationFrame(frame);
    last = null;
    if (playing && visible) frame = requestAnimationFrame(tick);
    button.innerHTML = icon(playing ? 'pause' : 'play', 16);
    button.setAttribute('aria-label', playing ? 'Pause demo' : 'Play demo');
  };

  button.addEventListener('click', () => { playing = !playing; update(); });
  new IntersectionObserver(entries => {
    visible = entries.at(-1).isIntersecting;
    update();
  }).observe(svg);
  draw();
  update();
}
