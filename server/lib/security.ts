/**
 * Pure Node security helpers for filename sanitization and CSV formula neutralization.
 */

export function sanitizeDownloadFilename(rawName: unknown, fallback = 'download.bin'): string {
  const str = typeof rawName === 'string' ? rawName : '';
  const baseName = str.split(/[\\/]/).pop() || '';
  const cleaned = baseName
    .replace(/[\u0000-\u001f\u007f<>:"/\\|?*]/g, '_')
    .replace(/^\.+/, '')
    .trim()
    .slice(0, 120);
  if (!cleaned || cleaned === '.' || cleaned === '..') {
    return fallback;
  }
  return cleaned;
}

export function neutralizeCsvCell(value: unknown): string {
  if (value === null || value === undefined) return '';
  const raw = String(value);
  if (/^\s*[+-]?\d+(\.\d+)?([eE][+-]?\d+)?\s*$/.test(raw)) {
    return raw;
  }
  if (/^[\t\r ]*[=+\-@]/.test(raw) || /^[\t\r]/.test(raw)) {
    return `'${raw}`;
  }
  return raw;
}
