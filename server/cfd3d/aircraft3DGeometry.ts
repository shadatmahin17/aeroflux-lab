import type { AircraftModelType } from '../../src/types/aerodynamics.ts';
import { AIRCRAFT_MODELS } from '../../src/shared/aircraftCatalog.ts';

export interface Vertex3D {
  x: number;
  y: number;
  z: number;
}

export interface Face3D {
  indices: number[];
  baseColor: string;
  isCanopy?: boolean;
  isWing?: boolean;
  isEngine?: boolean;
  isFlap?: boolean;
  isCockpit?: boolean;
  isIntake?: boolean;
  isAfterburner?: boolean;
  isStab?: boolean;
  surface?: 'upper' | 'lower';
  chordFraction?: number;
}

export interface Aircraft3DMeshData {
  vertices: Vertex3D[];
  faces: Face3D[];
  name: string;
  exhaustPoints?: Vertex3D[];
  intakePoints?: Vertex3D[];
}

export function computeFaceNormal(vertices: Vertex3D[], indices: number[]): Vertex3D {
  let x = 0;
  let y = 0;
  let z = 0;
  for (let i = 0; i < indices.length; i++) {
    const a = vertices[indices[i]];
    const b = vertices[indices[(i + 1) % indices.length]];
    x += (a.y - b.y) * (a.z + b.z);
    y += (a.z - b.z) * (a.x + b.x);
    z += (a.x - b.x) * (a.y + b.y);
  }
  const len = Math.hypot(x, y, z) || 1;
  return { x: x / len, y: y / len, z: z / len };
}

function orientOutward(vertices: Vertex3D[], face: Face3D, center: Vertex3D): void {
  const n = computeFaceNormal(vertices, face.indices);
  const c = face.indices.reduce(
    (acc, i) => ({ x: acc.x + vertices[i].x, y: acc.y + vertices[i].y, z: acc.z + vertices[i].z }),
    { x: 0, y: 0, z: 0 }
  );
  const k = face.indices.length;
  const d = (c.x / k - center.x) * n.x + (c.y / k - center.y) * n.y + (c.z / k - center.z) * n.z;
  if (d < 0) face.indices.reverse();
}

function orientLiftingSurfaces(mesh: Aircraft3DMeshData): Aircraft3DMeshData {
  for (const f of mesh.faces) {
    if (!f.surface) continue;
    const ny = computeFaceNormal(mesh.vertices, f.indices).y;
    if ((f.surface === 'upper' && ny < 0) || (f.surface === 'lower' && ny > 0)) f.indices.reverse();
  }
  return mesh;
}

function addNacelleBox(
  vertices: Vertex3D[],
  faces: Face3D[],
  b: number[],
  t: number[],
  color: string
): void {
  const all = [...b, ...t].map((i) => vertices[i]);
  const center = {
    x: all.reduce((s, v) => s + v.x, 0) / all.length,
    y: all.reduce((s, v) => s + v.y, 0) / all.length,
    z: all.reduce((s, v) => s + v.z, 0) / all.length,
  };
  const boxFaces: Face3D[] = [
    { indices: [b[0], b[1], b[3], b[2]], baseColor: color, isEngine: true },
    { indices: [b[0], b[2], t[2], t[0]], baseColor: color, isEngine: true },
    { indices: [b[1], t[1], t[3], b[3]], baseColor: color, isEngine: true },
    { indices: [b[0], t[0], t[1], b[1]], baseColor: '#020617', isEngine: true, isIntake: true },
    { indices: [b[2], b[3], t[3], t[2]], baseColor: '#0f172a', isEngine: true },
  ];
  for (const f of boxFaces) {
    orientOutward(vertices, f, center);
    faces.push(f);
  }
}

function createF22Geometry(aoaDeg = 0, airspeedKts = 350): Aircraft3DMeshData {
  const trimAngleDeg = Math.max(-20, Math.min(25, -aoaDeg * 0.65));
  const trimRad = (trimAngleDeg * Math.PI) / 180;
  const cosT = Math.cos(trimRad);
  const sinT = Math.sin(trimRad);

  const rotateStabilator = (p: Vertex3D): Vertex3D => {
    const dx = p.x - 2.8;
    const dy = p.y - 0.04;
    return {
      x: 2.8 + (dx * cosT - dy * sinT),
      y: 0.04 + (dx * sinT + dy * cosT),
      z: p.z,
    };
  };

  const stabR1 = rotateStabilator({ x: 3.8, y: -0.05, z: -2.95 });
  const stabR2 = rotateStabilator({ x: 4.8, y: -0.05, z: -2.65 });
  const stabR3 = rotateStabilator({ x: 4.7, y: 0.02, z: -0.85 });

  const stabL1 = rotateStabilator({ x: 3.8, y: -0.05, z: 2.95 });
  const stabL2 = rotateStabilator({ x: 4.8, y: -0.05, z: 2.65 });
  const stabL3 = rotateStabilator({ x: 4.7, y: 0.02, z: 0.85 });

  const finRootZ = 1.25;
  const finTipZ = finRootZ + (2.75 - 0.38) * Math.tan((28 * Math.PI) / 180);
  const nozzleAftX = airspeedKts >= 480 ? 5.4 : 5.25;

  const vertices: Vertex3D[] = [
    { x: -6.2, y: -0.05, z: 0.0 },
    { x: -4.8, y: 0.28, z: 0.0 },
    { x: -4.8, y: -0.25, z: 0.0 },
    { x: -4.6, y: 0.02, z: -0.75 },
    { x: -4.6, y: 0.02, z: 0.75 },
    { x: -3.4, y: 0.38, z: 0.0 },
    { x: -3.2, y: 0.08, z: -1.05 },
    { x: -3.2, y: 0.08, z: 1.05 },

    { x: -2.0, y: 0.95, z: 0.0 },
    { x: -0.8, y: 0.72, z: 0.0 },
    { x: -2.0, y: 0.58, z: -0.65 },
    { x: -2.0, y: 0.58, z: 0.65 },
    { x: -0.8, y: 0.50, z: -0.75 },
    { x: -0.8, y: 0.50, z: 0.75 },
    { x: -3.3, y: -0.35, z: 0.0 },

    { x: -1.8, y: -0.25, z: -1.35 },
    { x: -1.8, y: -0.72, z: -1.25 },
    { x: -1.8, y: -0.62, z: -0.55 },
    { x: -1.8, y: -0.15, z: -0.55 },
    { x: -1.8, y: -0.25, z: 1.35 },
    { x: -1.8, y: -0.72, z: 1.25 },
    { x: -1.8, y: -0.62, z: 0.55 },
    { x: -1.8, y: -0.15, z: 0.55 },

    { x: 0.2, y: 0.52, z: 0.0 },
    { x: 0.2, y: -0.58, z: 0.0 },
    { x: 0.2, y: 0.15, z: -1.55 },
    { x: 0.2, y: 0.15, z: 1.55 },
    { x: 2.8, y: 0.42, z: 0.0 },
    { x: 2.8, y: -0.45, z: 0.0 },
    { x: 2.6, y: 0.12, z: -1.35 },
    { x: 2.6, y: 0.12, z: 1.35 },

    { x: -2.8, y: 0.10, z: -1.1 },
    { x: -0.5, y: 0.06, z: -2.5 },
    { x: 1.1, y: 0.02, z: -5.4 },
    { x: 1.8, y: 0.02, z: -5.4 },
    { x: 1.9, y: 0.04, z: -4.0 },
    { x: 2.9, y: 0.08, z: -1.35 },
    { x: -2.8, y: 0.10, z: 1.1 },
    { x: -0.5, y: 0.06, z: 2.5 },
    { x: 1.1, y: 0.02, z: 5.4 },
    { x: 1.8, y: 0.02, z: 5.4 },
    { x: 1.9, y: 0.04, z: 4.0 },
    { x: 2.9, y: 0.08, z: 1.35 },

    { x: 1.5, y: 0.38, z: -1.25 },
    { x: 2.6, y: 2.75, z: -finTipZ },
    { x: 3.5, y: 2.75, z: -finTipZ },
    { x: 3.9, y: 0.30, z: -1.25 },
    { x: 1.5, y: 0.38, z: 1.25 },
    { x: 2.6, y: 2.75, z: finTipZ },
    { x: 3.5, y: 2.75, z: finTipZ },
    { x: 3.9, y: 0.30, z: 1.25 },

    { x: 2.8, y: 0.04, z: -1.15 },
    stabR1,
    stabR2,
    stabR3,
    { x: 2.8, y: 0.04, z: 1.15 },
    stabL1,
    stabL2,
    stabL3,

    { x: 4.5, y: 0.22, z: -0.8 },
    { x: 4.5, y: -0.25, z: -0.8 },
    { x: nozzleAftX, y: 0.12, z: -0.8 },
    { x: nozzleAftX, y: -0.15, z: -0.8 },
    { x: 4.5, y: 0.22, z: 0.8 },
    { x: 4.5, y: -0.25, z: 0.8 },
    { x: nozzleAftX, y: 0.12, z: 0.8 },
    { x: nozzleAftX, y: -0.15, z: 0.8 },
  ];

  const faces: Face3D[] = [
    { indices: [0, 1, 3], baseColor: '#334155', chordFraction: 0.05 },
    { indices: [0, 4, 1], baseColor: '#3b4d61', chordFraction: 0.05 },
    { indices: [0, 3, 2], baseColor: '#1e293b', chordFraction: 0.05 },
    { indices: [0, 2, 4], baseColor: '#1e293b', chordFraction: 0.05 },
    { indices: [1, 5, 6, 3], baseColor: '#334155', chordFraction: 0.15 },
    { indices: [1, 4, 7, 5], baseColor: '#3b4d61', chordFraction: 0.15 },
    { indices: [2, 3, 6, 14], baseColor: '#1e293b', chordFraction: 0.15 },
    { indices: [2, 14, 7, 4], baseColor: '#1e293b', chordFraction: 0.15 },

    { indices: [5, 8, 10], baseColor: '#f59e0b', isCanopy: true, chordFraction: 0.25 },
    { indices: [5, 11, 8], baseColor: '#d97706', isCanopy: true, chordFraction: 0.25 },
    { indices: [8, 9, 12, 10], baseColor: '#b45309', isCanopy: true, chordFraction: 0.35 },
    { indices: [8, 11, 13, 9], baseColor: '#f59e0b', isCanopy: true, chordFraction: 0.35 },

    { indices: [6, 10, 12, 25], baseColor: '#334155', chordFraction: 0.3 },
    { indices: [7, 26, 13, 11], baseColor: '#3b4d61', chordFraction: 0.3 },
    { indices: [14, 18, 17, 24], baseColor: '#0f172a', chordFraction: 0.3 },
    { indices: [14, 24, 21, 22], baseColor: '#0f172a', chordFraction: 0.3 },

    { indices: [15, 16, 17, 18], baseColor: '#020617', isIntake: true, chordFraction: 0.3 },
    { indices: [19, 22, 21, 20], baseColor: '#020617', isIntake: true, chordFraction: 0.3 },

    { indices: [9, 23, 25, 12], baseColor: '#334155', chordFraction: 0.45 },
    { indices: [9, 13, 26, 23], baseColor: '#3b4d61', chordFraction: 0.45 },
    { indices: [23, 27, 29, 25], baseColor: '#334155', chordFraction: 0.65 },
    { indices: [23, 26, 30, 27], baseColor: '#3b4d61', chordFraction: 0.65 },

    { indices: [24, 28, 29, 25], baseColor: '#1e293b', chordFraction: 0.55 },
    { indices: [24, 26, 30, 28], baseColor: '#1e293b', chordFraction: 0.55 },

    { indices: [31, 32, 33, 34, 35, 36, 25], surface: 'upper', baseColor: '#2563eb', isWing: true, chordFraction: 0.5 },
    { indices: [31, 25, 36, 35, 34, 33, 32], surface: 'lower', baseColor: '#1e293b', isWing: true, chordFraction: 0.5 },

    { indices: [37, 26, 42, 41, 40, 39, 38], surface: 'upper', baseColor: '#2563eb', isWing: true, chordFraction: 0.5 },
    { indices: [37, 38, 39, 40, 41, 42, 26], surface: 'lower', baseColor: '#1e293b', isWing: true, chordFraction: 0.5 },

    { indices: [43, 44, 45, 46], baseColor: '#3b82f6', chordFraction: 0.7 },
    { indices: [43, 46, 45, 44], baseColor: '#1d4ed8', chordFraction: 0.7 },
    { indices: [47, 48, 49, 50], baseColor: '#3b82f6', chordFraction: 0.7 },
    { indices: [47, 50, 49, 48], baseColor: '#1d4ed8', chordFraction: 0.7 },

    { indices: [51, 52, 53, 54], surface: 'upper', baseColor: '#38bdf8', isWing: true, isStab: true, chordFraction: 0.9 },
    { indices: [51, 54, 53, 52], surface: 'lower', baseColor: '#1e293b', isWing: true, isStab: true, chordFraction: 0.9 },
    { indices: [55, 56, 57, 58], surface: 'upper', baseColor: '#38bdf8', isWing: true, isStab: true, chordFraction: 0.9 },
    { indices: [55, 58, 57, 56], surface: 'lower', baseColor: '#1e293b', isWing: true, isStab: true, chordFraction: 0.9 },

    { indices: [27, 59, 60, 28], baseColor: '#0f172a', isEngine: true },
    { indices: [59, 61, 62, 60], baseColor: '#f97316', isEngine: true, isAfterburner: true },
    { indices: [28, 64, 63, 27], baseColor: '#0f172a', isEngine: true },
    { indices: [64, 66, 65, 63], baseColor: '#f97316', isEngine: true, isAfterburner: true },
  ];

  const exhaustPoints = [
    { x: nozzleAftX + 0.1, y: 0.0, z: -0.8 },
    { x: nozzleAftX + 0.1, y: 0.0, z: 0.8 },
  ];

  return orientLiftingSurfaces({
    vertices,
    faces,
    name: 'F-22 Raptor (5th-Gen Stealth Fighter)',
    exhaustPoints,
  });
}

const AIRLINER_REF_LIFT_N = 2.4e6;
function createAirlinerGeometry(flapDeg = 0, _airspeedKts = 490, liftForceN = 0): Aircraft3DMeshData {
  const vertices: Vertex3D[] = [];
  const faces: Face3D[] = [];

  const flapRad = (flapDeg * Math.PI) / 180;
  const flapDrop = flapDeg > 0 ? Math.sin(flapRad) * 0.55 : 0;
  const flapAft = flapDeg > 0 ? Math.cos(flapRad) * 0.22 : 0;

  const flexFactor = Math.max(-0.25, Math.min(1.2, liftForceN / AIRLINER_REF_LIFT_N));
  const tipFlexY = 0.55 * flexFactor;

  const numRings = 12;
  const numRad = 10;
  const length = 12.0;
  const radius = 1.15;

  for (let r = 0; r < numRings; r++) {
    const t = r / (numRings - 1);
    const x = -6.2 + t * length;

    let rad = radius;
    let yOffset = 0;
    if (r === 0) {
      rad = 0.08;
      yOffset = -0.15;
    } else if (r === 1) {
      rad = radius * 0.55;
      yOffset = -0.08;
    } else if (r === 2) {
      rad = radius * 0.88;
      yOffset = -0.02;
    } else if (r >= numRings - 3) {
      const tailT = (r - (numRings - 3)) / 2;
      rad = radius * (1 - tailT * 0.8);
      yOffset = tailT * 0.32;
    }

    for (let i = 0; i < numRad; i++) {
      const angle = (2 * Math.PI * i) / numRad;
      const y = Math.cos(angle) * rad + yOffset;
      const z = Math.sin(angle) * rad;
      vertices.push({ x, y, z });
    }
  }

  for (let r = 0; r < numRings - 1; r++) {
    for (let i = 0; i < numRad; i++) {
      const iNext = (i + 1) % numRad;
      const idx0 = r * numRad + i;
      const idx1 = r * numRad + iNext;
      const idx2 = (r + 1) * numRad + iNext;
      const idx3 = (r + 1) * numRad + i;

      const isCockpit = r === 1 && (i === 8 || i === 9 || i === 0 || i === 1);
      const isCheatline = (i === 2 || i === 7) && r >= 2 && r <= 8;
      const isBelly = i >= 4 && i <= 6;

      let baseColor = '#ffffff';
      if (isCockpit) {
        baseColor = '#0f172a';
      } else if (isCheatline) {
        baseColor = '#0284c7';
      } else if (isBelly) {
        baseColor = '#94a3b8';
      }

      faces.push({
        indices: [idx0, idx1, idx2, idx3],
        baseColor,
        isCanopy: isCockpit,
        chordFraction: r / numRings,
      });
    }
  }

  const wingRootIdx = vertices.length;

  vertices.push(
    { x: -0.6, y: -0.25, z: -1.1 },
    { x: 2.6 + flapAft, y: -0.25 - flapDrop, z: -1.1 },
    { x: 1.0, y: 0.15 + tipFlexY * 0.35, z: -4.2 },
    { x: 2.8 + flapAft * 0.7, y: 0.15 - flapDrop * 0.7 + tipFlexY * 0.35, z: -4.2 },
    { x: 2.6, y: 0.75 + tipFlexY, z: -7.4 },
    { x: 3.5, y: 0.75 + tipFlexY, z: -7.5 }
  );

  vertices.push(
    { x: -0.6, y: -0.25, z: 1.1 },
    { x: 2.6 + flapAft, y: -0.25 - flapDrop, z: 1.1 },
    { x: 1.0, y: 0.15 + tipFlexY * 0.35, z: 4.2 },
    { x: 2.8 + flapAft * 0.7, y: 0.15 - flapDrop * 0.7 + tipFlexY * 0.35, z: 4.2 },
    { x: 2.6, y: 0.75 + tipFlexY, z: 7.4 },
    { x: 3.5, y: 0.75 + tipFlexY, z: 7.5 }
  );

  faces.push(
    { indices: [wingRootIdx, wingRootIdx + 2, wingRootIdx + 3, wingRootIdx + 1], surface: 'upper', baseColor: '#38bdf8', isWing: true, isFlap: flapDeg > 0, chordFraction: 0.4 },
    { indices: [wingRootIdx + 1, wingRootIdx + 3, wingRootIdx + 2, wingRootIdx], surface: 'lower', baseColor: '#0369a1', isWing: true, isFlap: flapDeg > 0, chordFraction: 0.4 },
    { indices: [wingRootIdx + 2, wingRootIdx + 4, wingRootIdx + 5, wingRootIdx + 3], surface: 'upper', baseColor: '#0ea5e9', isWing: true, chordFraction: 0.6 },
    { indices: [wingRootIdx + 3, wingRootIdx + 5, wingRootIdx + 4, wingRootIdx + 2], surface: 'lower', baseColor: '#0284c7', isWing: true, chordFraction: 0.6 }
  );

  const lw = wingRootIdx + 6;
  faces.push(
    { indices: [lw, lw + 1, lw + 3, lw + 2], surface: 'upper', baseColor: '#38bdf8', isWing: true, isFlap: flapDeg > 0, chordFraction: 0.4 },
    { indices: [lw + 2, lw + 3, lw + 1, lw], surface: 'lower', baseColor: '#0369a1', isWing: true, isFlap: flapDeg > 0, chordFraction: 0.4 },
    { indices: [lw + 2, lw + 3, lw + 5, lw + 4], surface: 'upper', baseColor: '#0ea5e9', isWing: true, chordFraction: 0.6 },
    { indices: [lw + 4, lw + 5, lw + 3, lw + 2], surface: 'lower', baseColor: '#0284c7', isWing: true, chordFraction: 0.6 }
  );

  const engIdx = vertices.length;
  vertices.push(
    { x: 0.2, y: -1.05, z: -3.0 },
    { x: 0.2, y: -1.55, z: -3.0 },
    { x: 0.2, y: -1.30, z: -3.3 },
    { x: 0.2, y: -1.30, z: -2.7 },
    { x: 2.2, y: -1.05, z: -3.0 },
    { x: 2.2, y: -1.55, z: -3.0 },
    { x: 2.2, y: -1.30, z: -3.25 },
    { x: 2.2, y: -1.30, z: -2.75 }
  );

  vertices.push(
    { x: 0.2, y: -1.05, z: 3.0 },
    { x: 0.2, y: -1.55, z: 3.0 },
    { x: 0.2, y: -1.30, z: 3.3 },
    { x: 0.2, y: -1.30, z: 2.7 },
    { x: 2.2, y: -1.05, z: 3.0 },
    { x: 2.2, y: -1.55, z: 3.0 },
    { x: 2.2, y: -1.30, z: 3.25 },
    { x: 2.2, y: -1.30, z: 2.75 }
  );

  faces.push(
    { indices: [engIdx, engIdx + 2, engIdx + 6, engIdx + 4], baseColor: '#0284c7', isEngine: true },
    { indices: [engIdx + 2, engIdx + 1, engIdx + 5, engIdx + 6], baseColor: '#0369a1', isEngine: true },
    { indices: [engIdx + 1, engIdx + 3, engIdx + 7, engIdx + 5], baseColor: '#0369a1', isEngine: true },
    { indices: [engIdx + 3, engIdx, engIdx + 4, engIdx + 7], baseColor: '#0284c7', isEngine: true },
    { indices: [engIdx + 8, engIdx + 12, engIdx + 14, engIdx + 10], baseColor: '#0284c7', isEngine: true },
    { indices: [engIdx + 10, engIdx + 14, engIdx + 13, engIdx + 9], baseColor: '#0369a1', isEngine: true },
    { indices: [engIdx + 9, engIdx + 13, engIdx + 15, engIdx + 11], baseColor: '#0369a1', isEngine: true },
    { indices: [engIdx + 11, engIdx + 15, engIdx + 12, engIdx + 8], baseColor: '#0284c7', isEngine: true }
  );

  const wingUnderY = (x: number, zAbs: number): number => {
    const rLE = vertices[wingRootIdx];
    const rTE = vertices[wingRootIdx + 1];
    const mLE = vertices[wingRootIdx + 2];
    const mTE = vertices[wingRootIdx + 3];
    const t = (zAbs - Math.abs(rLE.z)) / (Math.abs(mLE.z) - Math.abs(rLE.z));
    const xLE = rLE.x + t * (mLE.x - rLE.x);
    const xTE = rTE.x + t * (mTE.x - rTE.x);
    const yLE = rLE.y + t * (mLE.y - rLE.y);
    const yTE = rTE.y + t * (mTE.y - rTE.y);
    const s = Math.max(0, Math.min(1, (x - xLE) / (xTE - xLE)));
    return yLE + s * (yTE - yLE);
  };
  const pylonX0 = 0.55;
  const pylonX1 = 2.0;
  for (const sgn of [-1, 1]) {
    const zc = 3.0 * sgn;
    const base = vertices.length;
    vertices.push(
      { x: pylonX0, y: wingUnderY(pylonX0, 3.0), z: zc },
      { x: pylonX1, y: wingUnderY(pylonX1, 3.0), z: zc },
      { x: pylonX1, y: -1.05, z: zc },
      { x: pylonX0, y: -1.05, z: zc }
    );
    faces.push(
      { indices: [base, base + 1, base + 2, base + 3], baseColor: '#94a3b8', isEngine: true },
      { indices: [base + 3, base + 2, base + 1, base], baseColor: '#64748b', isEngine: true }
    );
  }

  const tailIdx = vertices.length;
  vertices.push(
    { x: 3.6, y: 0.8, z: 0.0 },
    { x: 5.2, y: 3.5, z: 0.0 },
    { x: 5.8, y: 3.5, z: 0.0 },
    { x: 5.8, y: 0.5, z: 0.0 },
    { x: 4.6, y: 0.35, z: -3.2 },
    { x: 5.5, y: 0.35, z: -3.1 },
    { x: 4.6, y: 0.35, z: 3.2 },
    { x: 5.5, y: 0.35, z: 3.1 }
  );

  faces.push(
    { indices: [tailIdx, tailIdx + 1, tailIdx + 2, tailIdx + 3], baseColor: '#0284c7' },
    { indices: [tailIdx + 3, tailIdx + 2, tailIdx + 1, tailIdx], baseColor: '#0369a1' },
    { indices: [tailIdx, tailIdx + 4, tailIdx + 5, tailIdx + 3], surface: 'upper', baseColor: '#38bdf8', isWing: true, isStab: true },
    { indices: [tailIdx + 3, tailIdx + 5, tailIdx + 4, tailIdx], surface: 'lower', baseColor: '#0369a1', isWing: true, isStab: true },
    { indices: [tailIdx, tailIdx + 6, tailIdx + 7, tailIdx + 3], surface: 'upper', baseColor: '#38bdf8', isWing: true, isStab: true },
    { indices: [tailIdx + 3, tailIdx + 7, tailIdx + 6, tailIdx], surface: 'lower', baseColor: '#0369a1', isWing: true, isStab: true }
  );

  return orientLiftingSurfaces({ vertices, faces, name: 'Boeing 787 Dreamliner' });
}

function createConcordeGeometry(aoaDeg = 0, airspeedKts = 1050): Aircraft3DMeshData {
  const isDroop = airspeedKts < 280 || aoaDeg > 8;
  const droopRad = isDroop ? (5 * Math.PI) / 180 : 0;
  const cosD = Math.cos(droopRad);
  const sinD = Math.sin(droopRad);

  const rotateDroop = (p: Vertex3D): Vertex3D => {
    const dx = p.x - -4.2;
    const dy = p.y - 0.0;
    return {
      x: -4.2 + (dx * cosD - dy * sinD),
      y: 0.0 + (dx * sinD + dy * cosD),
      z: p.z,
    };
  };

  const nose0 = rotateDroop({ x: -8.8, y: -0.22, z: 0.0 });
  const nose1 = rotateDroop({ x: -6.8, y: 0.08, z: 0.0 });
  const nose2 = rotateDroop({ x: -6.8, y: -0.28, z: 0.0 });
  const nose3 = rotateDroop({ x: -6.8, y: -0.08, z: -0.52 });
  const nose4 = rotateDroop({ x: -6.8, y: -0.08, z: 0.52 });

  const vertices: Vertex3D[] = [
    nose0, nose1, nose2, nose3, nose4,
    { x: -4.2, y: 0.52, z: 0.0 },
    { x: -4.2, y: 0.0, z: -0.72 },
    { x: -4.2, y: 0.0, z: 0.72 },
    { x: 0.0, y: 0.62, z: 0.0 },
    { x: 0.0, y: -0.62, z: 0.0 },
    { x: 0.0, y: 0.0, z: -0.85 },
    { x: 0.0, y: 0.0, z: 0.85 },
    { x: 4.8, y: 0.48, z: 0.0 },
    { x: 4.8, y: -0.48, z: 0.0 },

    { x: -4.6, y: 0.02, z: -0.68 },
    { x: -1.2, y: -0.02, z: -2.8 },
    { x: 1.5, y: -0.04, z: -4.6 },
    { x: 3.8, y: -0.04, z: -5.0 },
    { x: 5.0, y: 0.02, z: -1.0 },
    { x: -4.6, y: 0.02, z: 0.68 },
    { x: -1.2, y: -0.02, z: 2.8 },
    { x: 1.5, y: -0.04, z: 4.6 },
    { x: 3.8, y: -0.04, z: 5.0 },
    { x: 5.0, y: 0.02, z: 1.0 },

    { x: 1.8, y: -0.88, z: -2.3 },
    { x: 1.8, y: -0.88, z: -1.4 },
    { x: 4.8, y: -0.88, z: -2.3 },
    { x: 4.8, y: -0.88, z: -1.4 },
    { x: 1.8, y: -0.88, z: 2.3 },
    { x: 1.8, y: -0.88, z: 1.4 },
    { x: 4.8, y: -0.88, z: 2.3 },
    { x: 4.8, y: -0.88, z: 1.4 },

    { x: 2.8, y: 0.58, z: 0.0 },
    { x: 5.2, y: 3.9, z: 0.0 },
    { x: 5.8, y: 0.25, z: 0.0 },

    { x: 1.8, y: -0.03, z: -2.3 },
    { x: 1.8, y: -0.03, z: -1.4 },
    { x: 4.8, y: -0.03, z: -2.3 },
    { x: 4.8, y: -0.03, z: -1.4 },
    { x: 1.8, y: -0.03, z: 2.3 },
    { x: 1.8, y: -0.03, z: 1.4 },
    { x: 4.8, y: -0.03, z: 2.3 },
    { x: 4.8, y: -0.03, z: 1.4 },
  ];

  const faces: Face3D[] = [
    { indices: [0, 1, 3], baseColor: '#ffffff', chordFraction: 0.05 },
    { indices: [0, 4, 1], baseColor: '#ffffff', chordFraction: 0.05 },
    { indices: [0, 3, 2], baseColor: '#e2e8f0', chordFraction: 0.05 },
    { indices: [0, 2, 4], baseColor: '#e2e8f0', chordFraction: 0.05 },

    { indices: [1, 5, 6, 3], baseColor: '#0284c7', isCanopy: true, chordFraction: 0.15 },
    { indices: [1, 4, 7, 5], baseColor: '#0369a1', isCanopy: true, chordFraction: 0.15 },
    { indices: [2, 3, 6, 9], baseColor: '#e2e8f0', chordFraction: 0.15 },
    { indices: [2, 9, 7, 4], baseColor: '#e2e8f0', chordFraction: 0.15 },

    { indices: [5, 8, 10, 6], baseColor: '#ffffff', chordFraction: 0.35 },
    { indices: [5, 7, 11, 8], baseColor: '#ffffff', chordFraction: 0.35 },
    { indices: [8, 12, 10], baseColor: '#ffffff', chordFraction: 0.65 },
    { indices: [8, 11, 12], baseColor: '#ffffff', chordFraction: 0.65 },
    { indices: [9, 10, 13], baseColor: '#e2e8f0', chordFraction: 0.65 },
    { indices: [9, 13, 11], baseColor: '#e2e8f0', chordFraction: 0.65 },

    { indices: [14, 15, 16, 17, 18, 10], surface: 'upper', baseColor: '#38bdf8', isWing: true, chordFraction: 0.5 },
    { indices: [14, 10, 18, 17, 16, 15], surface: 'lower', baseColor: '#0284c7', isWing: true, chordFraction: 0.5 },

    { indices: [19, 11, 23, 22, 21, 20], surface: 'upper', baseColor: '#38bdf8', isWing: true, chordFraction: 0.5 },
    { indices: [19, 20, 21, 22, 23, 11], surface: 'lower', baseColor: '#0284c7', isWing: true, chordFraction: 0.5 },

    { indices: [32, 33, 34], baseColor: '#1d4ed8', chordFraction: 0.8 },
    { indices: [32, 34, 33], baseColor: '#2563eb', chordFraction: 0.8 },
  ];

  addNacelleBox(vertices, faces, [24, 25, 26, 27], [35, 36, 37, 38], '#334155');
  addNacelleBox(vertices, faces, [28, 29, 30, 31], [39, 40, 41, 42], '#334155');

  const exhaustPoints = [
    { x: 4.9, y: -0.88, z: -1.85 },
    { x: 4.9, y: -0.88, z: 1.85 },
  ];

  return orientLiftingSurfaces({
    vertices,
    faces,
    name: 'Concorde SST (Mach 2.0 Supersonic Airliner)',
    exhaustPoints,
  });
}

function createAirfoilWingGeometry(
  camber = 0.02,
  thickness = 0.12,
  flapDeg = 0,
  spanOverride?: number,
  chordScaleOverride?: number,
  nameOverride?: string
): Aircraft3DMeshData {
  const vertices: Vertex3D[] = [];
  const faces: Face3D[] = [];

  const numRibs = 8;
  const span = spanOverride ?? 8.6;
  const numPts = 24;
  const SCALE = chordScaleOverride ?? 5.8;
  const P = 0.4;
  const HINGE = 0.7;

  const camberAt = (xc: number) =>
    camber > 0
      ? xc < P
        ? (camber / (P * P)) * (2 * P * xc - xc * xc)
        : (camber / Math.pow(1 - P, 2)) * (1 - 2 * P + 2 * P * xc - xc * xc)
      : 0;
  const flapRad = (Math.max(0, flapDeg) * Math.PI) / 180;
  const yHinge = camberAt(HINGE);

  const profile2D: { x: number; y: number }[] = [];
  const profileXc: number[] = [];
  for (let i = 0; i < numPts; i++) {
    const angle = (2 * Math.PI * i) / numPts;
    const xc = 0.5 * (1 - Math.cos(angle));
    const yt =
      5 *
      thickness *
      (0.2969 * Math.sqrt(Math.max(0.0005, xc)) -
        0.126 * xc -
        0.3516 * xc * xc +
        0.2843 * Math.pow(xc, 3) -
        0.1015 * Math.pow(xc, 4));

    let xn = xc;
    let yn = angle <= Math.PI ? camberAt(xc) + yt : camberAt(xc) - yt;

    if (flapRad > 0 && xc > HINGE) {
      const dx = xc - HINGE;
      const dy = yn - yHinge;
      xn = HINGE + dx * Math.cos(flapRad) + dy * Math.sin(flapRad);
      yn = yHinge - dx * Math.sin(flapRad) + dy * Math.cos(flapRad);
    }

    profile2D.push({ x: (xn - 0.25) * SCALE, y: yn * SCALE });
    profileXc.push(xc);
  }

  for (let r = 0; r < numRibs; r++) {
    const z = -span / 2 + (r / (numRibs - 1)) * span;
    for (const pt of profile2D) {
      vertices.push({ x: pt.x, y: pt.y, z });
    }
  }

  for (let r = 0; r < numRibs - 1; r++) {
    for (let i = 0; i < numPts; i++) {
      const iNext = (i + 1) % numPts;
      const idx0 = r * numPts + i;
      const idx1 = r * numPts + iNext;
      const idx2 = (r + 1) * numPts + iNext;
      const idx3 = (r + 1) * numPts + i;

      const isUpper = i < numPts / 2;
      const baseColor = isUpper ? '#0284c7' : '#0369a1';
      const chordFraction = (profileXc[i] + profileXc[iNext]) / 2;

      faces.push({
        indices: [idx0, idx3, idx2, idx1],
        baseColor,
        isWing: true,
        isFlap: flapRad > 0 && chordFraction > HINGE,
        surface: isUpper ? 'upper' : 'lower',
        chordFraction,
      });
    }
  }

  const leftCapIndices: number[] = [];
  const rightCapIndices: number[] = [];
  for (let i = 0; i < numPts; i++) {
    leftCapIndices.push(i);
    rightCapIndices.push((numRibs - 1) * numPts + i);
  }
  const leftCap: Face3D = { indices: leftCapIndices, baseColor: '#38bdf8', isWing: true };
  const rightCap: Face3D = { indices: rightCapIndices, baseColor: '#38bdf8', isWing: true };
  orientOutward(vertices, leftCap, { x: 0, y: 0, z: 0 });
  orientOutward(vertices, rightCap, { x: 0, y: 0, z: 0 });
  faces.push(leftCap, rightCap);

  return orientLiftingSurfaces({
    vertices,
    faces,
    name: nameOverride ?? (camber > 0 ? 'NACA 2412 Airfoil Wing' : 'NACA 0012 Symmetric Wing'),
  });
}

function createCylinder3DGeometry(): Aircraft3DMeshData {
  const vertices: Vertex3D[] = [];
  const faces: Face3D[] = [];

  const numRad = 24;
  const radius = 1.4;
  const height = 7.6;

  for (let i = 0; i < numRad; i++) {
    const angle = (2 * Math.PI * i) / numRad;
    vertices.push({ x: Math.cos(angle) * radius, y: -height / 2, z: Math.sin(angle) * radius });
  }

  for (let i = 0; i < numRad; i++) {
    const angle = (2 * Math.PI * i) / numRad;
    vertices.push({ x: Math.cos(angle) * radius, y: height / 2, z: Math.sin(angle) * radius });
  }

  for (let i = 0; i < numRad; i++) {
    const iNext = (i + 1) % numRad;
    faces.push({
      indices: [i, numRad + i, numRad + iNext, iNext],
      baseColor: i % 2 === 0 ? '#2563eb' : '#1d4ed8',
      chordFraction: i / numRad,
    });
  }

  const bottomCap: Face3D = { indices: Array.from({ length: numRad }, (_, i) => i), baseColor: '#334155' };
  const topCap: Face3D = { indices: Array.from({ length: numRad }, (_, i) => numRad + i), baseColor: '#334155' };
  orientOutward(vertices, bottomCap, { x: 0, y: 0, z: 0 });
  orientOutward(vertices, topCap, { x: 0, y: 0, z: 0 });
  faces.push(bottomCap, topCap);

  return { vertices, faces, name: 'Cylinder (Bluff Body Flow)' };
}

function createCustomAirfoilWingGeometry(
  rawCoords: [number, number][] | null | undefined,
  flapDeg = 0,
  name = 'Custom 2D Airfoil Wing'
): Aircraft3DMeshData {
  if (!rawCoords || rawCoords.length < 8) {
    return createAirfoilWingGeometry(0.0, 0.12, flapDeg);
  }

  const step = Math.max(1, Math.floor(rawCoords.length / 48));
  const sampled: [number, number][] = [];
  for (let i = 0; i < rawCoords.length; i += step) {
    sampled.push(rawCoords[i]);
  }
  if (
    sampled.length > 3 &&
    Math.hypot(
      sampled[0][0] - sampled[sampled.length - 1][0],
      sampled[0][1] - sampled[sampled.length - 1][1]
    ) < 1e-4
  ) {
    sampled.pop();
  }

  let leIdx = 0;
  let minX = Infinity;
  for (let i = 0; i < sampled.length; i++) {
    if (sampled[i][0] < minX) {
      minX = sampled[i][0];
      leIdx = i;
    }
  }

  const vertices: Vertex3D[] = [];
  const faces: Face3D[] = [];
  const numRibs = 8;
  const span = 8.6;
  const SCALE = 5.8;
  const HINGE = 0.7;
  const flapRad = (Math.max(0, flapDeg) * Math.PI) / 180;
  const yHinge = 0;

  const numPts = sampled.length;
  const profile2D: { x: number; y: number }[] = [];
  const profileXc: number[] = [];

  for (let i = 0; i < numPts; i++) {
    const xc = sampled[i][0];
    let xn = xc;
    let yn = sampled[i][1];

    if (flapRad > 0 && xc > HINGE) {
      const dx = xc - HINGE;
      const dy = yn - yHinge;
      xn = HINGE + dx * Math.cos(flapRad) + dy * Math.sin(flapRad);
      yn = yHinge - dx * Math.sin(flapRad) + dy * Math.cos(flapRad);
    }

    profile2D.push({ x: (xn - 0.25) * SCALE, y: yn * SCALE });
    profileXc.push(Math.max(0, Math.min(1, xc)));
  }

  for (let r = 0; r < numRibs; r++) {
    const z = -span / 2 + (r / (numRibs - 1)) * span;
    for (const pt of profile2D) {
      vertices.push({ x: pt.x, y: pt.y, z });
    }
  }

  for (let r = 0; r < numRibs - 1; r++) {
    for (let i = 0; i < numPts; i++) {
      const iNext = (i + 1) % numPts;
      const idx0 = r * numPts + i;
      const idx1 = r * numPts + iNext;
      const idx2 = (r + 1) * numPts + iNext;
      const idx3 = (r + 1) * numPts + i;

      const isUpper = i < leIdx;
      const baseColor = isUpper ? '#0284c7' : '#0369a1';
      const chordFraction = (profileXc[i] + profileXc[iNext]) / 2;

      faces.push({
        indices: [idx0, idx3, idx2, idx1],
        baseColor,
        isWing: true,
        isFlap: flapRad > 0 && chordFraction > HINGE,
        surface: isUpper ? 'upper' : 'lower',
        chordFraction,
      });
    }
  }

  const leftCapIndices: number[] = [];
  const rightCapIndices: number[] = [];
  for (let i = 0; i < numPts; i++) {
    leftCapIndices.push(i);
    rightCapIndices.push((numRibs - 1) * numPts + i);
  }
  const leftCap: Face3D = { indices: leftCapIndices, baseColor: '#38bdf8', isWing: true };
  const rightCap: Face3D = { indices: rightCapIndices, baseColor: '#38bdf8', isWing: true };
  orientOutward(vertices, leftCap, { x: 0, y: 0, z: 0 });
  orientOutward(vertices, rightCap, { x: 0, y: 0, z: 0 });
  faces.push(leftCap, rightCap);

  return orientLiftingSurfaces({ vertices, faces, name });
}

export interface ProceduralMeshSpec {
  type: AircraftModelType;
  flapDeg?: number;
  aoaDeg?: number;
  airspeedKts?: number;
  liftForceN?: number;
  customCoords?: [number, number][] | null;
  customName?: string;
}

export function getAircraft3DModelFromSpec(spec: ProceduralMeshSpec): Aircraft3DMeshData {
  const {
    type,
    flapDeg = 0,
    aoaDeg = 0,
    airspeedKts = 350,
    liftForceN = 0,
    customCoords = null,
    customName,
  } = spec;

  switch (type) {
    case 'f22':
      return createF22Geometry(aoaDeg, airspeedKts);
    case 'airliner':
      return createAirlinerGeometry(flapDeg, airspeedKts, liftForceN);
    case 'concorde':
      return createConcordeGeometry(aoaDeg, airspeedKts);
    case 'naca2412':
      return createAirfoilWingGeometry(0.02, 0.12, flapDeg);
    case 'naca0012':
      return createAirfoilWingGeometry(0.0, 0.12, flapDeg);
    case 'validation_wing':
      return createAirfoilWingGeometry(
        0.0,
        0.12,
        0,
        10.0,
        10.0 / 6.0,
        'Validation Wing: Rectangular AR 6 (NACA 0012)'
      );
    case 'custom_airfoil':
      return createCustomAirfoilWingGeometry(
        customCoords,
        flapDeg,
        customName ?? AIRCRAFT_MODELS.custom_airfoil.name
      );
    case 'custom_glb':
      return createAirfoilWingGeometry(0.02, 0.12, flapDeg);
    case 'cylinder':
      return createCylinder3DGeometry();
    default:
      return createF22Geometry(aoaDeg, airspeedKts);
  }
}

export function normalizeProceduralMeshToTunnel(
  mesh: Aircraft3DMeshData,
  canonicalMaxDim = 10.0,
  acLengthFraction = 0.35
): Aircraft3DMeshData {
  if (!mesh.vertices.length) return mesh;

  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (const v of mesh.vertices) {
    if (v.x < minX) minX = v.x;
    if (v.x > maxX) maxX = v.x;
    if (v.y < minY) minY = v.y;
    if (v.y > maxY) maxY = v.y;
    if (v.z < minZ) minZ = v.z;
    if (v.z > maxZ) maxZ = v.z;
  }

  const sizeX = maxX - minX;
  const sizeY = maxY - minY;
  const sizeZ = maxZ - minZ;
  const rawMax = Math.max(sizeX, sizeY, sizeZ);
  const s = rawMax > 1e-6 && Number.isFinite(rawMax) ? canonicalMaxDim / rawMax : 1.0;

  const acX = minX + acLengthFraction * sizeX;
  const acY = 0.5 * (minY + maxY);
  const acZ = 0.5 * (minZ + maxZ);

  const vertices = mesh.vertices.map((v) => ({
    x: (v.x - acX) * s,
    y: (v.y - acY) * s,
    z: (v.z - acZ) * s,
  }));

  const exhaustPoints = mesh.exhaustPoints?.map((v) => ({
    x: (v.x - acX) * s,
    y: (v.y - acY) * s,
    z: (v.z - acZ) * s,
  }));

  const intakePoints = mesh.intakePoints?.map((v) => ({
    x: (v.x - acX) * s,
    y: (v.y - acY) * s,
    z: (v.z - acZ) * s,
  }));

  return {
    ...mesh,
    vertices,
    exhaustPoints,
    intakePoints,
  };
}

export function proceduralMeshToTriangleSoup(
  mesh: Aircraft3DMeshData
): { positions: Float32Array; indices: Uint32Array } {
  const positions = new Float32Array(mesh.vertices.length * 3);
  for (let i = 0; i < mesh.vertices.length; i++) {
    positions[i * 3] = mesh.vertices[i].x;
    positions[i * 3 + 1] = mesh.vertices[i].y;
    positions[i * 3 + 2] = mesh.vertices[i].z;
  }

  const triIndices: number[] = [];
  for (const face of mesh.faces) {
    const idx = face.indices;
    if (idx.length < 3) continue;
    for (let i = 1; i < idx.length - 1; i++) {
      triIndices.push(idx[0], idx[i], idx[i + 1]);
    }
  }

  return {
    positions,
    indices: new Uint32Array(triIndices),
  };
}
