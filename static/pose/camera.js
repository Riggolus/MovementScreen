/**
 * camera.js
 * Opens the camera with as wide a view as the phone allows, so people fit in
 * the picture without standing as far away.
 */
const isUltraWide = d => d.kind === 'videoinput' && /ultra.?wide/i.test(d.label);
// Sensors are 4:3. Asking for 16:9 trims the short side, which is the width on an upright phone
const SIZE = { width: { ideal: 1280 }, height: { ideal: 960 } };
const ask = video => navigator.mediaDevices.getUserMedia({ video, audio: false });
const stop = stream => stream.getTracks().forEach(t => t.stop());

async function zoomOut(stream) {
  const [track] = stream.getVideoTracks(), { zoom } = track.getCapabilities?.() ?? {};
  if (zoom && zoom.min < (track.getSettings().zoom ?? 1)) await track.applyConstraints({ advanced: [{ zoom: zoom.min }] });
}

/**
 * @param {{facing: 'user' | 'environment', ultraWide?: boolean}} options
 * @returns {Promise<{stream: MediaStream, hasUltraWide: boolean}>} hasUltraWide only for the back camera
 */
export async function openCamera({ facing, ultraWide = false }) {
  let stream = await ask({ ...SIZE, facingMode: facing }).catch(() => ask(true)), wide = null;
  if (facing === 'environment') {
    // Camera names are only given once permission has been granted
    wide = (await navigator.mediaDevices.enumerateDevices().catch(() => [])).find(isUltraWide) ?? null;
    if (wide && ultraWide) {
      stop(stream); // phones often can't open two at once
      stream = await ask({ ...SIZE, deviceId: { exact: wide.deviceId } }).catch(() => ask({ ...SIZE, facingMode: facing }));
    }
  }
  await zoomOut(stream).catch(() => {});
  return { stream, hasUltraWide: !!wide };
}
