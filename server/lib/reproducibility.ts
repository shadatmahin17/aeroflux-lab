export type ValidationStatus = 'verified' | 'unverified' | 'failed';

export interface CoordinateSystemSpec {
  noseAxis: '-X';
  upAxis: '+Y';
  spanAxis: '+Z';
  handedness: 'right-handed';
  units: 'SI';
  tunnelReferenceMaxDim: number;
  aerodynamicCenterFraction: number;
}

export const CANONICAL_COORDINATE_SYSTEM: CoordinateSystemSpec = {
  noseAxis: '-X',
  upAxis: '+Y',
  spanAxis: '+Z',
  handedness: 'right-handed',
  units: 'SI',
  tunnelReferenceMaxDim: 10.0,
  aerodynamicCenterFraction: 0.35,
};

function canonicalStringify(value: unknown): string {
  if (value === null || typeof value !== 'object') {
    return JSON.stringify(value);
  }
  if (ArrayBuffer.isView(value)) {
    const view = new Uint8Array(value.buffer, value.byteOffset, Math.min(256, value.byteLength));
    let acc = `TypedArray(${value.byteLength}):`;
    for (let i = 0; i < view.length; i++) acc += view[i].toString(16);
    return acc;
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => canonicalStringify(item)).join(',')}]`;
  }
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalStringify(obj[k])}`).join(',')}}`;
}

/**
 * Deterministic 64-bit FNV-1a hexadecimal digest.
 */
export function computeDeterministicHash(payload: unknown): string {
  const serialized = canonicalStringify(payload);
  let h1 = 0x811c9dc5;
  let h2 = 0x811c9dc5;
  for (let i = 0; i < serialized.length; i++) {
    const ch = serialized.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= ch ^ (i & 0xff);
    h2 = Math.imul(h2, 0x01000193);
  }
  const part1 = (h1 >>> 0).toString(16).padStart(8, '0');
  const part2 = (h2 >>> 0).toString(16).padStart(8, '0');
  return `${part1}${part2}`;
}
