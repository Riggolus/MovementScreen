/**
 * save_file.js
 * Saves a file the user can keep. The website downloads it. The installed app can't
 * download, so there Android asks where to put it (FilePlugin.java).
 */
const PIECE = 384 * 1024; // a backup can be large, and is handed to Android in pieces. A multiple of 3, so the base64 joins up

function toBase64(bytes) {
  let text = '';
  for (let i = 0; i < bytes.length; i += 8192) text += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return btoa(text);
}

/**
 * @param {string[]} pieces - the text
 * @returns {Promise<string|null>} where to find it, to show the user, or null if they changed their mind
 */
export async function saveFile(pieces, type, name, { files = globalThis.Capacitor?.isNativePlatform?.() ? globalThis.Capacitor.Plugins.Files : null } = {}) {
  const blob = new Blob(pieces, { type });
  if (files) {
    await files.begin();
    for (let i = 0; i < blob.size; i += PIECE) await files.add({ data: toBase64(new Uint8Array(await blob.slice(i, i + PIECE).arrayBuffer())) });
    return (await files.save({ name, type })).saved ? 'It is where you chose to save it.' : null;
  }
  const url = URL.createObjectURL(blob);
  const link = Object.assign(document.createElement('a'), { href: url, download: name });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
  return 'Check your downloads.';
}
