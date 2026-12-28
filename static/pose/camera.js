/**
 * camera.js
 * Opens the camera with as wide a view as the phone allows, so people fit in
 * the picture without standing as far away.
 */
const isUltraWide = d => d.kind === 'videoinput' && /ultra.?wide/i.test(d.label);
// Sensors are 4:3. Asking for 16:9 trims the short side, which is the width on an upright phone
const WIDE = { width: { ideal: 1280 }, height: { ideal: 960 } };
const PLAIN = { width: { ideal: 1280 }, height: { ideal: 720 } };
const PICTURE_MS = 3500, ZOOM_MS = 1000, BLACK = 6; // brightness out of 255
const wait = ms => new Promise(done => setTimeout(done, ms));
const ask = video => navigator.mediaDevices.getUserMedia({ video, audio: false });
const stop = stream => stream.getTracks().forEach(t => t.stop());
/** Cameras that gave no picture when asked for a wide view, so the next set doesn't wait again. */
const plainOnly = new Set();

async function zoomOut(stream) {
  const [track] = stream.getVideoTracks(), { zoom } = track.getCapabilities?.() ?? {};
  if (zoom && zoom.min < (track.getSettings().zoom ?? 1)) await track.applyConstraints({ advanced: [{ zoom: zoom.min }] });
}

/** Waits for a frame that isn't black. */
async function hasPicture(video) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 16;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  for (const end = performance.now() + PICTURE_MS; performance.now() < end; await wait(60)) {
    if (video.readyState < 2 || !video.videoWidth) continue;
    ctx.drawImage(video, 0, 0, 16, 16);
    if (ctx.getImageData(0, 0, 16, 16).data.some((v, i) => i % 4 !== 3 && v > BLACK)) return true;
  }
  return false;
}

/**
 * Opens a camera and shows it in `video`, once there is a picture to see.
 * @param {HTMLVideoElement} video
 * @param {{facing: 'user' | 'environment', ultraWide?: boolean, isStopped: () => boolean, onStream: (s: MediaStream) => void}} options
 *   onStream gets each stream as it opens, so the caller can always release it
 * @returns {Promise<{hasUltraWide: boolean, picture: boolean}>} hasUltraWide only for the back camera;
 *   picture is false when it opened but showed nothing. Rejects when no camera can be opened
 */
export async function openCamera(video, { facing, ultraWide = false, isStopped, onStream }) {
  let hasUltraWide = false;
  const show = stream => {
    onStream(stream);
    if (isStopped()) { stop(stream); return; }
    video.srcObject = stream;
    video.play().catch(() => {}); // some browsers don't start again by themselves after a change of camera
  };
  const open = size => ask({ ...size, facingMode: facing }).catch(() => ask(true));

  if (!plainOnly.has(facing)) {
    let stream = await open(WIDE);
    if (facing === 'environment' && !isStopped()) {
      // Camera names are only given once permission has been granted
      const wide = (await navigator.mediaDevices.enumerateDevices().catch(() => [])).find(isUltraWide);
      hasUltraWide = !!wide;
      if (wide && ultraWide) {
        stop(stream); // phones often can't open two at once
        stream = await ask({ ...WIDE, deviceId: { exact: wide.deviceId } }).catch(() => open(WIDE));
      }
      // Not on the front camera, where zooming can leave some phones without a picture
      await Promise.race([zoomOut(stream).catch(() => {}), wait(ZOOM_MS)]);
    }
    show(stream);
    if (isStopped() || await hasPicture(video)) return { hasUltraWide, picture: true };
    stop(stream);
    if (isStopped()) return { hasUltraWide, picture: true };
  }
  show(await open(PLAIN));
  const picture = isStopped() || await hasPicture(video);
  if (picture && !isStopped()) plainOnly.add(facing);
  return { hasUltraWide, picture };
}
