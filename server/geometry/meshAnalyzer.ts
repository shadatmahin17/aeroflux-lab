import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import * as THREE from 'three';
import {
  type AeroCalibration,
  type AxisDir,
  type BoundingBoxDims,
  DEFAULT_CALIBRATION,
  type ModelClass,
  axisToTuple,
  computeOrientationMatrixArray,
  sanitizeCalibration,
} from '../../src/lib/calibration.ts';
import type {
  MeshAnalyzeResponse,
  MeshPcaAnalysis,
  MeshReanalyzeRequest,
  MeshStatsSummary,
  MeshValidationReportDto,
} from '../../src/shared/cfdContracts.ts';
import type { AircraftModelType } from '../../src/types/aerodynamics.ts';
import { normalizePositionsToTunnel, parseGlbBufferNode } from './glbNodeParser.ts';
import { validateRawTriangleSoup } from './meshValidator.ts';

const TUNNEL_BASE_SCALE = 10.0;
const MAX_CACHED_MESHES = 16;

interface CachedAnalyzedMesh {
  geometryHash: string;
  fileName: string;
  fileSizeBytes: number;
  unitPositions: Float32Array;
  indices: Uint32Array;
  unitBounds: BoundingBoxDims;
  rawCenter: [number, number, number];
  normScale: number;
  meshStats: MeshStatsSummary;
  validation: MeshValidationReportDto;
  pca: MeshPcaAnalysis;
  calibration: AeroCalibration;
}

const meshAnalysisCache = new Map<string, CachedAnalyzedMesh>();
const presetGlbCache = new Map<
  string,
  { positions: Float32Array; indices: Uint32Array }
>();

const PRESET_GLB_SPECS: Record<
  string,
  { relPath: string; rotationOffset: [number, number, number]; positionOffset: [number, number, number] }
> = {
  airliner: {
    relPath: 'public/models/boeing_787.glb',
    rotationOffset: [0, Math.PI, 0],
    positionOffset: [0, 0, 0],
  },
  concorde: {
    relPath: 'public/models/concorde_free_with_interior.glb',
    rotationOffset: [0, 0, 0],
    positionOffset: [0, 0, 0],
  },
  naca2412: {
    relPath: 'public/models/airfoil.glb',
    rotationOffset: [Math.PI / 2, 0, -Math.PI / 2],
    positionOffset: [0, 0, 0],
  },
  f22: {
    relPath: 'public/models/f22_raptor.glb',
    rotationOffset: [0, Math.PI, 0],
    positionOffset: [0, 0, 0],
  },
};

function cacheAnalyzedMesh(entry: CachedAnalyzedMesh): void {
  if (meshAnalysisCache.has(entry.geometryHash)) {
    meshAnalysisCache.delete(entry.geometryHash);
  }
  meshAnalysisCache.set(entry.geometryHash, entry);
  while (meshAnalysisCache.size > MAX_CACHED_MESHES) {
    const oldest = meshAnalysisCache.keys().next().value;
    if (oldest !== undefined) meshAnalysisCache.delete(oldest);
    else break;
  }
}

function vectorToNearestAxisDir(v: [number, number, number]): AxisDir {
  const ax = Math.abs(v[0]);
  const ay = Math.abs(v[1]);
  const az = Math.abs(v[2]);
  if (ax >= ay && ax >= az) return v[0] >= 0 ? '+X' : '-X';
  if (ay >= ax && ay >= az) return v[1] >= 0 ? '+Y' : '-Y';
  return v[2] >= 0 ? '+Z' : '-Z';
}

function axisIndexToDir(axisIdx: 0 | 1 | 2, sign: 1 | -1): AxisDir {
  if (axisIdx === 0) return sign > 0 ? '+X' : '-X';
  if (axisIdx === 1) return sign > 0 ? '+Y' : '-Y';
  return sign > 0 ? '+Z' : '-Z';
}

function samplePointsStrided(positions: Float32Array, maxSamples: number): Float32Array {
  const vertCount = Math.floor(positions.length / 3);
  if (vertCount <= maxSamples) return positions;
  const step = Math.max(1, Math.floor(vertCount / maxSamples));
  const out: number[] = [];
  for (let i = 0; i < vertCount; i += step) {
    const x = positions[i * 3];
    const y = positions[i * 3 + 1];
    const z = positions[i * 3 + 2];
    if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
      out.push(x, y, z);
    }
  }
  return new Float32Array(out);
}

export function computeMeshPcaFromPositions(unitPositions: Float32Array): MeshPcaAnalysis {
  const pts = samplePointsStrided(unitPositions, 12000);
  const n = Math.floor(pts.length / 3);
  if (n < 6) {
    return {
      principalAxis: [-1, 0, 0],
      pcaNoseAxis: '-X',
      asymmetryConfidence: 0,
      elongationRatio: 1,
      corrected180: false,
      note: 'Insufficient vertices for PCA; keeping nominal axis.',
    };
  }

  let mx = 0;
  let my = 0;
  let mz = 0;
  for (let i = 0; i < n; i++) {
    mx += pts[i * 3];
    my += pts[i * 3 + 1];
    mz += pts[i * 3 + 2];
  }
  mx /= n;
  my /= n;
  mz /= n;

  let cxx = 0;
  let cxy = 0;
  let cxz = 0;
  let cyy = 0;
  let cyz = 0;
  let czz = 0;
  for (let i = 0; i < n; i++) {
    const dx = pts[i * 3] - mx;
    const dy = pts[i * 3 + 1] - my;
    const dz = pts[i * 3 + 2] - mz;
    cxx += dx * dx;
    cxy += dx * dy;
    cxz += dx * dz;
    cyy += dy * dy;
    cyz += dy * dz;
    czz += dz * dz;
  }

  const invN = 1 / n;
  const a = [
    [cxx * invN, cxy * invN, cxz * invN],
    [cxy * invN, cyy * invN, cyz * invN],
    [cxz * invN, cyz * invN, czz * invN],
  ];
  const v = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];

  for (let iter = 0; iter < 24; iter++) {
    let p = 0;
    let q = 1;
    let maxOff = Math.abs(a[0][1]);
    if (Math.abs(a[0][2]) > maxOff) {
      p = 0;
      q = 2;
      maxOff = Math.abs(a[0][2]);
    }
    if (Math.abs(a[1][2]) > maxOff) {
      p = 1;
      q = 2;
      maxOff = Math.abs(a[1][2]);
    }
    if (maxOff < 1e-10) break;

    const app = a[p][p];
    const aqq = a[q][q];
    const apq = a[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t =
      tau >= 0
        ? 1 / (tau + Math.sqrt(1 + tau * tau))
        : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    a[p][p] = app - t * apq;
    a[q][q] = aqq + t * apq;
    a[p][q] = 0;
    a[q][p] = 0;

    for (let r = 0; r < 3; r++) {
      if (r !== p && r !== q) {
        const arp = a[r][p];
        const arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
      }
    }

    for (let r = 0; r < 3; r++) {
      const vrp = v[r][p];
      const vrq = v[r][q];
      v[r][p] = c * vrp - s * vrq;
      v[r][q] = s * vrp + c * vrq;
    }
  }

  const order = [0, 1, 2].sort((i, j) => a[j][j] - a[i][i]);
  const e0 = order[0];
  const e1 = order[1];
  const e2 = order[2];
  const lambda1 = Math.max(1e-9, a[e0][e0]);
  const lambda2 = Math.max(1e-9, a[e1][e1]);
  const elongationRatio = Number((lambda1 / lambda2).toFixed(2));
  const pc1: [number, number, number] = [v[0][e0], v[1][e0], v[2][e0]];

  let minProj = Infinity;
  let maxProj = -Infinity;
  const proj = new Float32Array(n);
  const radSq = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const dx = pts[i * 3] - mx;
    const dy = pts[i * 3 + 1] - my;
    const dz = pts[i * 3 + 2] - mz;
    const t = dx * pc1[0] + dy * pc1[1] + dz * pc1[2];
    proj[i] = t;
    const rx = dx - t * pc1[0];
    const ry = dy - t * pc1[1];
    const rz = dz - t * pc1[2];
    radSq[i] = rx * rx + ry * ry + rz * rz;
    if (t < minProj) minProj = t;
    if (t > maxProj) maxProj = t;
  }

  const spanLen = Math.max(1e-4, maxProj - minProj);
  const tipBand = spanLen * 0.24;
  let negSumR = 0;
  let negCount = 0;
  let posSumR = 0;
  let posCount = 0;

  for (let i = 0; i < n; i++) {
    const t = proj[i];
    if (t <= minProj + tipBand) {
      negSumR += Math.sqrt(radSq[i]);
      negCount++;
    } else if (t >= maxProj - tipBand) {
      posSumR += Math.sqrt(radSq[i]);
      posCount++;
    }
  }

  const negMeanR = negCount > 0 ? negSumR / negCount : 0;
  const posMeanR = posCount > 0 ? posSumR / posCount : 0;
  const maxMeanR = Math.max(1e-5, negMeanR, posMeanR);
  const asymmetryConfidence = Number((Math.abs(posMeanR - negMeanR) / maxMeanR).toFixed(3));

  const noseSign = negMeanR <= posMeanR ? -1 : 1;
  const orientedPc1: [number, number, number] = [
    pc1[0] * noseSign,
    pc1[1] * noseSign,
    pc1[2] * noseSign,
  ];
  const pcaNoseAxis = vectorToNearestAxisDir(orientedPc1);

  return {
    principalAxis: orientedPc1,
    pcaNoseAxis,
    asymmetryConfidence,
    elongationRatio,
    corrected180: false,
    principalAxes: [
      orientedPc1,
      [v[0][e1], v[1][e1], v[2][e1]],
      [v[0][e2], v[1][e2], v[2][e2]],
    ],
    note: `PCA principal axis ${pcaNoseAxis} (elongation ${elongationRatio.toFixed(1)}x)`,
  };
}

function computeCanonicalMirrorSymmetry(pts: Float32Array, axisIdx: 0 | 1 | 2): number {
  const n = Math.floor(pts.length / 3);
  if (n < 12) return 0.5;

  const otherA = ((axisIdx + 1) % 3) as 0 | 1 | 2;
  const otherB = ((axisIdx + 2) % 3) as 0 | 1 | 2;

  let minK = Infinity, maxK = -Infinity;
  let minA = Infinity, maxA = -Infinity;
  let minB = Infinity, maxB = -Infinity;

  for (let i = 0; i < n; i++) {
    const vk = pts[i * 3 + axisIdx];
    const va = pts[i * 3 + otherA];
    const vb = pts[i * 3 + otherB];
    if (vk < minK) minK = vk;
    if (vk > maxK) maxK = vk;
    if (va < minA) minA = va;
    if (va > maxA) maxA = va;
    if (vb < minB) minB = vb;
    if (vb > maxB) maxB = vb;
  }

  const spanK = Math.max(1e-4, maxK - minK);
  const spanA = Math.max(1e-4, maxA - minA);
  const spanB = Math.max(1e-4, maxB - minB);

  const bins = 6;
  const posGrid = new Float32Array(bins * bins);
  const negGrid = new Float32Array(bins * bins);

  for (let i = 0; i < n; i++) {
    const vk = pts[i * 3 + axisIdx];
    if (Math.abs(vk) < 0.03 * spanK) continue;
    const ba = Math.min(bins - 1, Math.max(0, Math.floor(((pts[i * 3 + otherA] - minA) / spanA) * bins)));
    const bb = Math.min(bins - 1, Math.max(0, Math.floor(((pts[i * 3 + otherB] - minB) / spanB) * bins)));
    const cell = ba * bins + bb;
    if (vk > 0) posGrid[cell] += 1;
    else negGrid[cell] += 1;
  }

  let intersection = 0;
  let total = 0;
  for (let c = 0; c < bins * bins; c++) {
    intersection += Math.min(posGrid[c], negGrid[c]);
    total += Math.max(posGrid[c], negGrid[c]);
  }
  return total > 0 ? intersection / total : 0.5;
}

export function calibrateFromPositions(
  unitPositions: Float32Array,
  bounds: BoundingBoxDims,
  fileName: string,
  pca: MeshPcaAnalysis
): { calibration: AeroCalibration; pca: MeshPcaAnalysis } {
  const pts = samplePointsStrided(unitPositions, 14000);
  const n = Math.floor(pts.length / 3);
  const spans: [number, number, number] = [bounds.x, bounds.y, bounds.z];
  const symScores: [number, number, number] = [
    computeCanonicalMirrorSymmetry(pts, 0),
    computeCanonicalMirrorSymmetry(pts, 1),
    computeCanonicalMirrorSymmetry(pts, 2),
  ];

  const axesBySpan = ([0, 1, 2] as const).slice().sort((a, b) => spans[a] - spans[b]);
  const minAxis = axesBySpan[0];
  const midAxis = axesBySpan[1];
  const maxAxis = axesBySpan[2];

  let vertAxis: 0 | 1 | 2;
  let longAxis: 0 | 1 | 2;
  let spanAxis: 0 | 1 | 2;

  if (spans[minAxis] < spans[midAxis] * 0.72) {
    vertAxis = minAxis;
    const pair = ([0, 1, 2] as const).filter((ax) => ax !== vertAxis) as [0 | 1 | 2, 0 | 1 | 2];
    const [a0, a1] = pair;
    const diffSym = symScores[a0] - symScores[a1];
    if (Math.abs(diffSym) > 0.04) {
      spanAxis = diffSym > 0 ? a0 : a1;
      longAxis = spanAxis === a0 ? a1 : a0;
    } else {
      longAxis = spans[a0] >= spans[a1] ? a0 : a1;
      spanAxis = longAxis === a0 ? a1 : a0;
    }
  } else if (spans[maxAxis] >= spans[midAxis] * 1.65) {
    longAxis = maxAxis;
    vertAxis = longAxis !== 1 ? 1 : 2;
    spanAxis = (3 - longAxis - vertAxis) as 0 | 1 | 2;
  } else {
    vertAxis = 1;
    longAxis = symScores[0] <= symScores[2] ? 0 : 2;
    spanAxis = longAxis === 0 ? 2 : 0;
  }

  let minV = Infinity, maxV = -Infinity;
  for (let i = 0; i < n; i++) {
    const val = pts[i * 3 + vertAxis];
    if (val < minV) minV = val;
    if (val > maxV) maxV = val;
  }
  const spanV = Math.max(1e-4, maxV - minV);
  const capBandV = spanV * 0.25;
  let topSpanSum = 0, topCount = 0;
  let botSpanSum = 0, botCount = 0;
  for (let i = 0; i < n; i++) {
    const val = pts[i * 3 + vertAxis];
    const absLat = Math.abs(pts[i * 3 + spanAxis]);
    if (val >= maxV - capBandV) {
      topSpanSum += absLat;
      topCount++;
    } else if (val <= minV + capBandV) {
      botSpanSum += absLat;
      botCount++;
    }
  }
  const topMeanLat = topCount > 0 ? topSpanSum / topCount : 1;
  const botMeanLat = botCount > 0 ? botSpanSum / botCount : 1;
  const upSign: 1 | -1 =
    vertAxis === 1
      ? botMeanLat < topMeanLat * 0.72
        ? -1
        : 1
      : topMeanLat <= botMeanLat
        ? 1
        : -1;
  const upAxis = axisIndexToDir(vertAxis, upSign);

  let minL = Infinity, maxL = -Infinity;
  for (let i = 0; i < n; i++) {
    const val = pts[i * 3 + longAxis];
    if (val < minL) minL = val;
    if (val > maxL) maxL = val;
  }
  const spanL = Math.max(1e-4, maxL - minL);
  const tipBandL = spanL * 0.26;
  let negR = 0, negC = 0, negMinV = Infinity, negMaxV = -Infinity;
  let posR = 0, posC = 0, posMinV = Infinity, posMaxV = -Infinity;

  for (let i = 0; i < n; i++) {
    const lVal = pts[i * 3 + longAxis];
    const vVal = pts[i * 3 + vertAxis];
    const sVal = pts[i * 3 + spanAxis];
    const r = Math.hypot(vVal, sVal);
    if (lVal <= minL + tipBandL) {
      negR += r;
      negC++;
      if (vVal < negMinV) negMinV = vVal;
      if (vVal > negMaxV) negMaxV = vVal;
    } else if (lVal >= maxL - tipBandL) {
      posR += r;
      posC++;
      if (vVal < posMinV) posMinV = vVal;
      if (vVal > posMaxV) posMaxV = vVal;
    }
  }

  const negMeanR = negC > 0 ? negR / negC : 0;
  const posMeanR = posC > 0 ? posR / posC : 0;
  const negVertSpread = negC > 0 ? Math.max(0, negMaxV - negMinV) : 0;
  const posVertSpread = posC > 0 ? Math.max(0, posMaxV - posMinV) : 0;

  const negTailScore = negMeanR + negVertSpread * 0.45;
  const posTailScore = posMeanR + posVertSpread * 0.45;
  let noseSign: 1 | -1 = negTailScore <= posTailScore ? -1 : 1;

  const pcaTuple = axisToTuple(pca.pcaNoseAxis);
  if (Math.abs(pcaTuple[longAxis]) > 0.5 && pca.asymmetryConfidence >= 0.16) {
    noseSign = pcaTuple[longAxis] > 0 ? 1 : -1;
  }
  const noseAxis = axisIndexToDir(longAxis, noseSign);

  const L = Math.max(0.05, spans[longAxis]);
  const W = Math.max(0.05, spans[spanAxis]);
  const H = Math.max(0.05, spans[vertAxis]);
  const spanToLen = W / L;
  const heightToLen = H / L;
  const lowerName = fileName.toLowerCase();

  let modelClass: ModelClass = 'other';
  if (/\b(car|sedan|coupe|suv|truck|f1|formula|racecar|auto|vehicle|buggy)\b/.test(lowerName)) {
    modelClass = 'car';
  } else if (/\b(rocket|missile|falcon|saturn|booster|torpedo)\b/.test(lowerName)) {
    modelClass = 'rocket';
  } else if (/\b(glider|sailplane|soarer)\b/.test(lowerName)) {
    modelClass = 'glider';
  } else if (/\b(uav|drone|reaper|predator|rq|mq)\b/.test(lowerName)) {
    modelClass = 'uav';
  } else if (/\b(f22|f16|f35|f18|f15|su|mig|eurofighter|rafale|fighter|delta|concorde|sr71)\b/.test(lowerName)) {
    modelClass = 'delta_fighter';
  } else if (/\b(787|777|747|737|a320|a350|a380|airliner|boeing|airbus|cessna|plane|aircraft)\b/.test(lowerName)) {
    modelClass = 'airliner';
  } else if (/\b(cylinder|cube|sphere|bluff|box|block)\b/.test(lowerName)) {
    modelClass = 'bluff_body';
  } else if (L >= 2.1 * Math.max(W, H) && Math.abs(W - H) / Math.max(W, H) < 0.35) {
    modelClass = 'rocket';
  } else if (spanToLen >= 1.25 && heightToLen <= 0.25) {
    modelClass = 'glider';
  } else if (spanToLen >= 0.78 && heightToLen <= 0.34) {
    modelClass = 'airliner';
  } else if (spanToLen >= 0.55 && heightToLen <= 0.29) {
    modelClass = 'delta_fighter';
  } else if (spanToLen >= 0.32 && spanToLen <= 0.65 && heightToLen >= 0.24 && heightToLen <= 0.55 && botMeanLat >= topMeanLat * 0.95) {
    modelClass = 'car';
  } else if (heightToLen >= 0.45 && spanToLen < 0.75) {
    modelClass = 'bluff_body';
  } else {
    modelClass = 'uav';
  }

  const presets: Record<ModelClass, Partial<AeroCalibration>> = {
    airliner: {
      scaleHint: 1.05, cl0: 0.28, cd0: 0.024, liftSlope: 5.1, oswaldEfficiency: 0.85,
      stallAngleDeg: 15.5, wingtipVortexStrength: 0.75, viscosity: 0.22, wakeTurbulenceOnset: 0.45,
      cruiseSpeedMs: 245, aoaMinDeg: -8, aoaMaxDeg: 20,
    },
    delta_fighter: {
      scaleHint: 1.0, cl0: 0.08, cd0: 0.02, liftSlope: 3.9, oswaldEfficiency: 0.74,
      stallAngleDeg: 24.0, wingtipVortexStrength: 0.9, viscosity: 0.2, wakeTurbulenceOnset: 0.65,
      cruiseSpeedMs: 320, aoaMinDeg: -10, aoaMaxDeg: 32,
    },
    glider: {
      scaleHint: 1.12, cl0: 0.34, cd0: 0.011, liftSlope: 5.8, oswaldEfficiency: 0.94,
      stallAngleDeg: 14.0, wingtipVortexStrength: 0.42, viscosity: 0.14, wakeTurbulenceOnset: 0.35,
      cruiseSpeedMs: 42, aoaMinDeg: -6, aoaMaxDeg: 16,
    },
    uav: {
      scaleHint: 1.0, cl0: 0.22, cd0: 0.021, liftSlope: 5.3, oswaldEfficiency: 0.88,
      stallAngleDeg: 16.0, wingtipVortexStrength: 0.58, viscosity: 0.18, wakeTurbulenceOnset: 0.42,
      cruiseSpeedMs: 75, aoaMinDeg: -8, aoaMaxDeg: 18,
    },
    car: {
      scaleHint: 0.95, cl0: -0.18, cd0: 0.32, liftSlope: 1.1, oswaldEfficiency: 0.6,
      stallAngleDeg: 0, wingtipVortexStrength: 0.35, viscosity: 0.38, wakeTurbulenceOnset: 0.8,
      cruiseSpeedMs: 55, aoaMinDeg: -5, aoaMaxDeg: 8,
    },
    rocket: {
      scaleHint: 1.05, cl0: 0.0, cd0: 0.16, liftSlope: 1.4, oswaldEfficiency: 0.65,
      stallAngleDeg: 0, wingtipVortexStrength: 0.22, viscosity: 0.16, wakeTurbulenceOnset: 0.35,
      cruiseSpeedMs: 380, aoaMinDeg: -10, aoaMaxDeg: 14,
    },
    bluff_body: {
      scaleHint: 0.9, cl0: 0.0, cd0: 0.95, liftSlope: 0.5, oswaldEfficiency: 0.5,
      stallAngleDeg: 0, wingtipVortexStrength: 0.2, viscosity: 0.55, wakeTurbulenceOnset: 0.9,
      cruiseSpeedMs: 45, aoaMinDeg: -10, aoaMaxDeg: 15,
    },
    other: { ...DEFAULT_CALIBRATION },
  };

  const base = presets[modelClass];
  const confidence = Number(
    Math.min(0.96, 0.58 + pca.asymmetryConfidence * 0.35 + (pca.elongationRatio > 1.3 ? 0.1 : 0)).toFixed(2)
  );

  const calibration = sanitizeCalibration({
    ...DEFAULT_CALIBRATION,
    ...base,
    modelClass,
    noseAxis,
    upAxis,
    confidence,
  });

  const maxDim = Math.max(bounds.x, bounds.y, bounds.z, 1e-6);
  const updatedPca: MeshPcaAnalysis = {
    ...pca,
    corrected180: false,
    boundingBox: bounds,
    aspectRatios: {
      xy: Number((bounds.x / Math.max(1e-4, bounds.y)).toFixed(3)),
      xz: Number((bounds.x / Math.max(1e-4, bounds.z)).toFixed(3)),
      yz: Number((bounds.y / Math.max(1e-4, bounds.z)).toFixed(3)),
    },
    suggestedClass: modelClass,
    note: `PCA + symmetry aligned nose ${noseAxis}, up ${upAxis} (elongation ${pca.elongationRatio.toFixed(1)}x)`,
  };

  // Suppress unused variable warnings while preserving readability
  void maxDim;

  return { calibration, pca: updatedPca };
}

function buildAnalyzeResponse(
  entry: CachedAnalyzedMesh,
  calibration: AeroCalibration,
  flipNose = false,
  yawDeg = 0
): MeshAnalyzeResponse {
  const orientMat = computeOrientationMatrixArray(
    calibration.noseAxis,
    calibration.upAxis,
    flipNose
  );
  const yawRad = (yawDeg * Math.PI) / 180;
  const mat = new THREE.Matrix4().fromArray(orientMat);
  if (Math.abs(yawRad) > 1e-6) {
    const yawMat = new THREE.Matrix4().makeRotationY(yawRad);
    mat.premultiply(yawMat);
  }
  const m = mat.elements;
  const sx =
    Math.abs(m[0]) * entry.unitBounds.x +
    Math.abs(m[4]) * entry.unitBounds.y +
    Math.abs(m[8]) * entry.unitBounds.z;
  const sy =
    Math.abs(m[1]) * entry.unitBounds.x +
    Math.abs(m[5]) * entry.unitBounds.y +
    Math.abs(m[9]) * entry.unitBounds.z;
  const sz =
    Math.abs(m[2]) * entry.unitBounds.x +
    Math.abs(m[6]) * entry.unitBounds.y +
    Math.abs(m[10]) * entry.unitBounds.z;

  const maxB = Math.max(entry.unitBounds.x, entry.unitBounds.y, entry.unitBounds.z, 1e-4);
  const scaleToTunnel = TUNNEL_BASE_SCALE / maxB;

  return {
    geometryHash: entry.geometryHash,
    fileName: entry.fileName,
    fileSizeBytes: entry.fileSizeBytes,
    calibration,
    bounds: entry.unitBounds,
    normalizedBounds: {
      x: Number((sx * scaleToTunnel).toFixed(4)),
      y: Number((sy * scaleToTunnel).toFixed(4)),
      z: Number((sz * scaleToTunnel).toFixed(4)),
    },
    normalizedCenter: [0, 0, 0],
    normalizedScale: Number(scaleToTunnel.toFixed(4)),
    orientationMatrix: Array.from(m),
    estimatedNoseAxis: entry.pca.pcaNoseAxis,
    estimatedUpAxis: calibration.upAxis,
    pcaConfidence: entry.pca.asymmetryConfidence,
    pca: entry.pca,
    meshStats: entry.meshStats,
    validation: entry.validation,
  };
}

/**
 * Parses and analyzes an uploaded `.glb` binary buffer server-side:
 * validates triangle topology, runs 3D Jacobi PCA + mirror symmetry,
 * infers aerodynamic class presets, and caches geometry by SHA-256 content hash.
 */
export async function analyzeGlbBuffer(
  buffer: Uint8Array | ArrayBuffer,
  fileName: string
): Promise<MeshAnalyzeResponse> {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const geometryHash = createHash('sha256').update(bytes).digest('hex').slice(0, 16);

  const parsed = await parseGlbBufferNode(bytes);
  const rawPca = computeMeshPcaFromPositions(parsed.unitPositions);
  const { calibration, pca } = calibrateFromPositions(
    parsed.unitPositions,
    parsed.unitBounds,
    fileName,
    rawPca
  );
  const validation = validateRawTriangleSoup(parsed.unitPositions, parsed.indices);

  const entry: CachedAnalyzedMesh = {
    geometryHash,
    fileName,
    fileSizeBytes: bytes.byteLength,
    unitPositions: parsed.unitPositions,
    indices: parsed.indices,
    unitBounds: parsed.unitBounds,
    rawCenter: parsed.rawCenter,
    normScale: parsed.normScale,
    meshStats: parsed.meshStats,
    validation,
    pca,
    calibration,
  };
  cacheAnalyzedMesh(entry);

  return buildAnalyzeResponse(entry, calibration, false, 0);
}

/**
 * Re-evaluates orientation & bounds for a previously analyzed geometry hash.
 */
export function reanalyzeCachedGeometry(req: MeshReanalyzeRequest): MeshAnalyzeResponse | null {
  const entry = meshAnalysisCache.get(req.geometryHash);
  if (!entry) return null;

  const updatedCal = sanitizeCalibration({
    ...entry.calibration,
    noseAxis: req.noseAxis ?? entry.calibration.noseAxis,
    upAxis: req.upAxis ?? entry.calibration.upAxis,
  });

  if (req.fileName && req.fileName !== entry.fileName) {
    const recomputed = calibrateFromPositions(
      entry.unitPositions,
      entry.unitBounds,
      req.fileName,
      entry.pca
    );
    entry.calibration = sanitizeCalibration({
      ...recomputed.calibration,
      noseAxis: req.noseAxis ?? recomputed.calibration.noseAxis,
      upAxis: req.upAxis ?? recomputed.calibration.upAxis,
    });
    entry.pca = recomputed.pca;
  } else {
    entry.calibration = updatedCal;
  }

  return buildAnalyzeResponse(entry, entry.calibration, Boolean(req.flipNose), req.yawDeg ?? 0);
}

/**
 * Returns oriented, tunnel-normalized triangle buffers `[x,y,z...]` + `indices` for a
 * cached custom `.glb` hash so the server SDF & BVH match `buildOrientedCustomGlbRoot` exactly.
 */
export function getOrientedGlbTriangles(
  geometryHash: string,
  calibration: AeroCalibration | null | undefined,
  flipNose = false,
  yawDeg = 0
): { positions: Float32Array; indices: Uint32Array } | null {
  const entry = meshAnalysisCache.get(geometryHash);
  if (!entry) return null;

  const cal = sanitizeCalibration(calibration ?? entry.calibration);
  const matArray = computeOrientationMatrixArray(cal.noseAxis, cal.upAxis, flipNose);
  const mat = new THREE.Matrix4().fromArray(matArray);
  const yawRad = (yawDeg * Math.PI) / 180;
  if (Math.abs(yawRad) > 1e-6) {
    mat.premultiply(new THREE.Matrix4().makeRotationY(yawRad));
  }

  const count = Math.floor(entry.unitPositions.length / 3);
  const oriented = new Float32Array(count * 3);
  const tmp = new THREE.Vector3();
  for (let i = 0; i < count; i++) {
    tmp
      .set(
        entry.unitPositions[i * 3],
        entry.unitPositions[i * 3 + 1],
        entry.unitPositions[i * 3 + 2]
      )
      .applyMatrix4(mat);
    oriented[i * 3] = tmp.x;
    oriented[i * 3 + 1] = tmp.y;
    oriented[i * 3 + 2] = tmp.z;
  }

  const normalized = normalizePositionsToTunnel(oriented, TUNNEL_BASE_SCALE, 0.35);
  return { positions: normalized, indices: entry.indices };
}

/**
 * Loads, orients, and normalizes built-in preset `.glb` assets from `/public/models/*.glb`
 * with exact parity to `loadGlbAircraftModel` in the Three.js client.
 */
export async function loadPresetGlbTriangles(
  modelType: AircraftModelType
): Promise<{ positions: Float32Array; indices: Uint32Array } | null> {
  const spec = PRESET_GLB_SPECS[modelType];
  if (!spec) return null;

  const existing = presetGlbCache.get(modelType);
  if (existing) return existing;

  const absPath = path.resolve(process.cwd(), spec.relPath);
  if (!fs.existsSync(absPath)) return null;

  const fileBytes = fs.readFileSync(absPath);
  const parsed = await parseGlbBufferNode(fileBytes);
  const count = Math.floor(parsed.rawPositions.length / 3);
  const cx = parsed.rawCenter[0];
  const cy = parsed.rawCenter[1];
  const cz = parsed.rawCenter[2];

  const euler = new THREE.Euler(
    spec.rotationOffset[0],
    spec.rotationOffset[1],
    spec.rotationOffset[2],
    'XYZ'
  );
  const rotMat = new THREE.Matrix4().makeRotationFromEuler(euler);
  const posMat = new THREE.Matrix4().makeTranslation(
    spec.positionOffset[0],
    spec.positionOffset[1],
    spec.positionOffset[2]
  );
  rotMat.premultiply(posMat);

  const oriented = new Float32Array(count * 3);
  const tmp = new THREE.Vector3();
  for (let i = 0; i < count; i++) {
    tmp
      .set(
        parsed.rawPositions[i * 3] - cx,
        parsed.rawPositions[i * 3 + 1] - cy,
        parsed.rawPositions[i * 3 + 2] - cz
      )
      .applyMatrix4(rotMat);
    oriented[i * 3] = tmp.x;
    oriented[i * 3 + 1] = tmp.y;
    oriented[i * 3 + 2] = tmp.z;
  }

  const normalized = normalizePositionsToTunnel(oriented, TUNNEL_BASE_SCALE, 0.35);
  const result = { positions: normalized, indices: parsed.indices };
  presetGlbCache.set(modelType, result);
  return result;
}
