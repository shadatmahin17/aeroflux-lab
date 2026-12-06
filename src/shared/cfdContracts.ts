import type {
  AeroTelemetry,
  AircraftModelConfig,
  AircraftModelType,
  ChordwiseCpStation,
  SimulationParams,
} from '../types/aerodynamics.ts';
import type { AeroCalibration, AxisDir, BoundingBoxDims } from '../lib/calibration.ts';
import type { CustomAirfoilOverride, CustomGlbOverride } from './aircraftCatalog.ts';

export interface BenchmarkPolarPoint {
  aoa: number;
  cl2d: number;
  cd2d: number;
}

export interface BenchmarkCpStation {
  xc: number;
  cpUpper: number;
  cpLower: number;
}

export interface BenchmarkDeviationMetrics {
  datasetName: string;
  reference: string;
  reynoldsRef: number;
  aoaClampedDeg: number;
  refCl2d: number;
  refCd2d: number;
  refCl3dFinite: number;
  refCd3dFinite: number;
  deltaClVs2d: number;
  deltaCdVs2d: number;
  deltaClVs3dFinite: number;
  deltaCdVs3dFinite: number;
  rmseClAttached: number;
  rmseCdAttached: number;
}

export interface AlphaSweepPoint {
  alphaDeg: number;
  cl: number;
  cd: number;
  cdi: number;
  ldRatio: number;
}

export interface PolarSweepPoint {
  aoa: number;
  cl: number;
  cd: number;
  ld: number;
}

export interface BenchmarkOverlayPayload {
  datasetId: 'naca0012' | 'naca2412';
  name: string;
  reference: string;
  reynoldsRef: number;
  machRef: number;
  alphaZeroLiftDeg: number;
  stallAngleDeg: number;
  clMax2d: number;
  cdMin2d: number;
  polar2D: BenchmarkPolarPoint[];
  polar3DFinite: Array<{ aoa: number; cl3d: number; cd3d: number }>;
  cpStations: BenchmarkCpStation[];
  deviation: BenchmarkDeviationMetrics | null;
}

export interface Solve3DRequest {
  modelType: AircraftModelType;
  angle_of_attack: number;
  airspeed_kts: number;
  altitude_ft: number;
  flaps_deg: number;
  customAirfoil?: CustomAirfoilOverride | null;
  customGlb?: CustomGlbOverride | null;
  includeSweeps?: boolean;
}

export interface Solve3DResponse {
  resolvedModel: AircraftModelConfig;
  telemetry: AeroTelemetry;
  cpStations: ChordwiseCpStation[];
  polarSweep: PolarSweepPoint[];
  alphaSweep: AlphaSweepPoint[];
  effectiveStallAngles: {
    posStallAngle: number;
    negStallAngle: number;
  };
  benchmark: BenchmarkOverlayPayload | null;
}

export interface BenchmarkMatchRequest {
  modelType: 'naca0012' | 'naca2412' | 'validation_wing';
  targetRe?: number;
  targetMach?: number;
}

export interface BenchmarkMatchResponse {
  altitude_ft: number;
  airspeed_kts: number;
  actualRe: number;
  actualMach: number;
}

export interface EnvelopeCellDto {
  speedKts: number;
  altFt: number;
  mach: number;
  cl: number;
  cd: number;
  ldRatio: number;
  qKpa: number;
  isStalled: boolean;
}

export interface EnvelopeDragRowDto {
  aoa: number;
  cd0: number;
  cdi: number;
  cdSep: number;
  cdWave: number;
  cdTotal: number;
  ldRatio: number;
  cl: number;
}

export interface EnvelopeIsoMachCurveDto {
  mach: number;
  pts: Array<{ speedKts: number; altFt: number }>;
}

export interface Envelope3DRequest {
  modelType: AircraftModelType;
  angle_of_attack: number;
  airspeed_kts: number;
  altitude_ft: number;
  flaps_deg: number;
  customAirfoil?: CustomAirfoilOverride | null;
  customGlb?: CustomGlbOverride | null;
}

export interface Envelope3DResponse {
  speeds: number[];
  altitudes: number[];
  cells: EnvelopeCellDto[];
  isoMachCurves: EnvelopeIsoMachCurveDto[];
  dragSweep: EnvelopeDragRowDto[];
}

export interface LearningEvalRequest {
  module: 'atmosphere' | 'cp-stall' | 'lifting-line' | 'boundary-layer' | 'benchmark-match';
  modelType?: AircraftModelType;
  foilId?: 'naca0012' | 'naca2412';
  altitude_m?: number;
  altitude_ft?: number;
  velocity_ms?: number;
  airspeed_kts?: number;
  chord_m?: number;
  aoa_deg?: number;
  mach?: number;
  reynolds?: number;
  xc?: number;
  cd0?: number;
  wingspan_m?: number;
  wingArea_m2?: number;
  aspectRatio?: number;
  sweepDeg?: number;
  oswaldEfficiency?: number;
  targetRe?: number;
  targetMach?: number;
  customAirfoil?: CustomAirfoilOverride | null;
  customGlb?: CustomGlbOverride | null;
}

export interface LearningEvalResponse {
  module: string;
  telemetry?: AeroTelemetry;
  cpStations?: ChordwiseCpStation[];
  alphaSweep?: AlphaSweepPoint[];
  benchmark?: BenchmarkOverlayPayload | null;
  benchmarkMatch?: BenchmarkMatchResponse;
  atmosphere?: {
    altitude_m: number;
    temperature_K: number;
    pressure_Pa: number;
    density_kg_m3: number;
    dynamicViscosity_Pa_s: number;
    speedOfSound_ms: number;
    speedOfSound_kts: number;
    densityRatioSeaLevel: number;
  };
  dimensionless?: {
    mach: number;
    reynolds: number;
    knudsen: number;
    dynamicPressure_Pa: number;
    prandtlGlauertFactor: number;
    compressibilityRegime: string;
    reynoldsRegime: string;
    reynoldsRegimeLabel: string;
    continuumValid: boolean;
    regimeWarnings: Array<{
      code: string;
      severity: 'info' | 'warning' | 'critical';
      title: string;
      detail: string;
    }>;
  };
  isaProfile?: Array<{
    hKm: number;
    tempK: number;
    densityRatio: number;
    pressureRatio: number;
  }>;
  cpStallEval?: {
    effStall: number;
    isStalled: boolean;
    degPastStall: number;
    beta: number;
    cl2d: number;
    separationXc: number;
    xTransitionUpper: number;
    stagnationXc: number;
    clIntegrated: number;
    suctionPercentage: number;
    kuttaTeDeltaCp: number;
    maxAdversePressureGrad: number;
    boundaryLayerRegime: string;
    xfoilStations: BenchmarkCpStation[];
    benchmarkName: string;
    benchmarkReference: string;
  };
  finiteWingComparison?: {
    aspectRatio: number;
    oswaldEfficiency: number;
    clAlpha_per_rad: number;
    cl: number;
    cl2dOp?: number;
    cl3dOp?: number;
    finiteFactor?: number;
    cdi: number;
    cdTotal?: number;
    ldOp?: number;
    ldMaxTheory?: number;
    inducedAlpha_deg: number;
    downwashAngle_deg: number;
    equivalentCirculation_m2_s: number;
    ellipticRootCirculation_m2_s: number;
    lift_N?: number;
  };
  liftingLineSweep3D?: Array<{
    aoa: number;
    cl2d: number;
    cd2d: number;
    cl3d: number;
    cd3d: number;
  }>;
  boundaryLayerEval?: {
    laminarMeanCf: number;
    turbulentMeanCf: number;
    laminarLocalCf: number;
    turbulentLocalCf: number;
    turbulentWingCdf: number;
    reCurve: Array<{ logRe: number; lamMeanCf: number; turbMeanCf: number }>;
    chordCurve: Array<{ xc: number; lamLocalCf: number; turbLocalCf: number }>;
  };
}

export interface MeshValidationReportDto {
  triangleCount: number;
  vertexCount: number;
  degenerateTriangleCount: number;
  disconnectedComponents: number;
  invertedNormalCount: number;
  nonManifoldEdgeCount: number;
  isWatertightApprox: boolean;
  unitScaleWarning: string | null;
  warnings: string[];
  passed: boolean;
}

export interface MeshPcaAnalysis {
  principalAxis: [number, number, number];
  pcaNoseAxis: AxisDir;
  asymmetryConfidence: number;
  elongationRatio: number;
  corrected180: boolean;
  note: string;
  boundingBox?: BoundingBoxDims;
  aspectRatios?: { xy: number; xz: number; yz: number };
  principalAxes?: number[][];
  suggestedClass?: AeroCalibration['modelClass'];
}

export interface MeshStatsSummary {
  meshCount: number;
  vertexCount: number;
  triangleCount: number;
  optimizedTextures: number;
}

export interface MeshAnalyzeResponse {
  geometryHash: string;
  fileName: string;
  fileSizeBytes: number;
  calibration: AeroCalibration;
  bounds: BoundingBoxDims;
  normalizedBounds: BoundingBoxDims;
  normalizedCenter: [number, number, number];
  normalizedScale: number;
  orientationMatrix: number[];
  estimatedNoseAxis: AxisDir;
  estimatedUpAxis: AxisDir;
  pcaConfidence: number;
  pca: MeshPcaAnalysis;
  meshStats: MeshStatsSummary;
  validation: MeshValidationReportDto;
}

export interface MeshReanalyzeRequest {
  geometryHash: string;
  fileName?: string;
  noseAxis?: AxisDir;
  upAxis?: AxisDir;
  flipNose?: boolean;
  yawDeg?: number;
}

export interface ProceduralMeshRequest {
  modelType: AircraftModelType;
  flapsDeg?: number;
  aoaDeg?: number;
  airspeedKts?: number;
  liftForceN?: number;
  normalizeToTunnel?: boolean;
  customAirfoilCoords?: [number, number][] | null;
}

export interface ProceduralMeshFace {
  indices: number[];
  baseColor?: string;
  isCanopy?: boolean;
  isWing?: boolean;
  isEngine?: boolean;
  isFlap?: boolean;
  isCockpit?: boolean;
  isIntake?: boolean;
  isAfterburner?: boolean;
  isStab?: boolean;
  isControlSurface?: boolean;
  surface?: 'upper' | 'lower';
  chordFraction?: number;
}

export interface ProceduralMeshResponse {
  modelType: AircraftModelType;
  name?: string;
  vertices: Array<{ x: number; y: number; z: number }>;
  faces: ProceduralMeshFace[];
  exhaustPoints?: Array<{ x: number; y: number; z: number }>;
  bounds: {
    minX: number;
    maxX: number;
    minY: number;
    maxY: number;
    minZ: number;
    maxZ: number;
  };
}

export interface SurfaceHeatmapMeta {
  modelType: AircraftModelType;
  aoaDeg: number;
  airspeed_kts: number;
  mach: number;
  cl: number;
  cd: number;
  flapsDeg?: number;
  isStalled?: boolean;
  vertexCount: number;
  meshKey?: string;
  colorFormat?: 'f32' | 'u8';
}

export interface DynamicEmitterFrame {
  xSpawn: number;
  xRecycle: number;
  yMid: number;
  yHalf: number;
  zHalf: number;
  halfLength: number;
  modelHeight: number;
  modelSpan: number;
  chordRef: number;
  dsMax: number;
}

export type ModelFlowArchetype =
  | 'extruded_2d_wing'
  | 'winged_aircraft'
  | 'slender_delta'
  | 'bluff_body';

export interface ModelFlowProfile {
  archetype: ModelFlowArchetype;
  label: string;
  detail: string;
  halfSpan: number;
  meanChord: number;
  aspectRatio: number;
  taperRatio: number;
  thicknessRatio: number;
  vortexCoreScale: number;
  boundaryLayerScale: number;
  centerRakeShare: number;
  upwashPrecompY: number;
  wingVerticalSpan: number;
  centerVerticalSpan: number;
  pivInnerYFrac: number;
  pivOuterYFrac: number;
  pivInnerZFrac: number;
  xSpawn: number;
  xRecycle: number;
}

export interface SmokeRakeSeed {
  x: number;
  y: number;
  z: number;
  role: 'centerline' | 'wing' | 'tip' | 'wake';
}

export interface ModelBoundingBox {
  center: { x: number; y: number; z: number };
  minX: number;
  maxX: number;
  halfY: number;
  halfZ: number;
  lengthX: number;
}

export interface EulerianGrid3D {
  nx: number;
  ny: number;
  nz: number;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
  aoaDeg: number;
  vInf: number;
  /** Interleaved 7 floats per voxel: [u, v, w, cpClamped, vorticity, isSeparated, sdfDist] */
  data: Float32Array;
}

export interface StreamlinePoint3D {
  x: number;
  y: number;
  z: number;
  speed: number;
  pressureCoeff: number;
  pressureCoeffClamped: number;
  vorticity: number;
  isSeparated: boolean;
}

export interface StreamlineRibbon3D {
  role: SmokeRakeSeed['role'];
  points: StreamlinePoint3D[];
}

export interface QuiverArrow3D {
  x: number;
  y: number;
  z: number;
  u: number;
  v: number;
  w: number;
  speed: number;
}

export interface FlowField3DRequest {
  modelType: AircraftModelType;
  aoaDeg: number;
  airspeed_kts: number;
  mach: number;
  altitude_ft: number;
  flapsDeg: number;
  viscosity: number;
  isStalled: boolean;
  cl: number;
  cd: number;
  timeSec?: number;
  rakeSpread?: number;
  layerGap?: number;
  streamlineResolution?: number;
  streamlineCount?: number;
  smokeDensity?: number;
  includeStreamlines?: boolean;
  includeQuiver?: boolean;
  unifiedRake?: boolean;
  geometryHash?: string | null;
  flipNose?: boolean;
  yawDeg?: number;
  customAirfoilCoords?: [number, number][] | null;
  calibration?: AeroCalibration | null;
}

export interface FlowField3DMeta {
  solverModel: string;
  vInf: number;
  noseX: number;
  halfSpan: number;
  isUnsteady: boolean;
  emitterFrame: DynamicEmitterFrame;
  modelBounds: ModelBoundingBox;
  flowProfile: ModelFlowProfile;
  referenceSpanSection?: {
    leX: number;
    teX: number;
    quarterChordX: number;
    chord: number;
    yMid: number;
    thickness: number;
  } | null;
  streamlines: StreamlineRibbon3D[];
  quiverVectors: QuiverArrow3D[];
  gridHeader: {
    nx: number;
    ny: number;
    nz: number;
    minX: number;
    maxX: number;
    minY: number;
    maxY: number;
    minZ: number;
    maxZ: number;
    aoaDeg: number;
    vInf: number;
  };
}

export interface FlowField3DResult {
  meta: FlowField3DMeta;
  grid: EulerianGrid3D;
}

export interface Report3DRequest {
  format: 'pdf' | 'markdown' | 'json' | 'telemetry-json' | 'telemetry-csv';
  modelType: AircraftModelType;
  params: SimulationParams;
  customAirfoil?: CustomAirfoilOverride | null;
  customGlb?: CustomGlbOverride | null;
}

// ---------------------------------------------------------------------------
// Binary Codecs for High-Density 3D Flow Fields ('AF3D') & Heatmaps ('AFHM')
// ---------------------------------------------------------------------------

const MAGIC_AF3D = 0x44334641; // 'AF3D' little-endian
const MAGIC_AFHM = 0x4d484641; // 'AFHM' little-endian
const MAGIC_AFHC = 0x43484641; // 'AFHC' little-endian
const MAGIC_AFH8 = 0x38484641; // 'AFH8' little-endian (Uint8 RGB, 4x smaller)

export function packFlowField3DBinary(meta: FlowField3DMeta, gridData: Float32Array): ArrayBuffer {
  const metaJson = JSON.stringify(meta);
  const encoder = new TextEncoder();
  const metaBytes = encoder.encode(metaJson);
  const headerBytes = 12;
  const alignedDataOffset = Math.ceil((headerBytes + metaBytes.byteLength) / 4) * 4;
  const totalBytes = alignedDataOffset + gridData.byteLength;

  const buf = new ArrayBuffer(totalBytes);
  const view = new DataView(buf);
  view.setUint32(0, MAGIC_AF3D, true);
  view.setUint32(4, 1, true); // version 1
  view.setUint32(8, metaBytes.byteLength, true);

  new Uint8Array(buf, headerBytes, metaBytes.byteLength).set(metaBytes);
  new Float32Array(buf, alignedDataOffset, gridData.length).set(gridData);
  return buf;
}

export function unpackFlowField3DBinary(buffer: ArrayBuffer): FlowField3DResult {
  if (buffer.byteLength < 16) {
    throw new Error('Invalid AF3D flow-field payload (truncated header).');
  }
  const view = new DataView(buffer);
  const magic = view.getUint32(0, true);
  if (magic !== MAGIC_AF3D) {
    throw new Error('Invalid AF3D binary magic header.');
  }
  const metaLength = view.getUint32(8, true);
  const headerBytes = 12;
  const alignedDataOffset = Math.ceil((headerBytes + metaLength) / 4) * 4;
  if (alignedDataOffset > buffer.byteLength) {
    throw new Error('Invalid AF3D payload (corrupt metadata length).');
  }
  const metaJson = new TextDecoder().decode(new Uint8Array(buffer, headerBytes, metaLength));
  const meta = JSON.parse(metaJson) as FlowField3DMeta;
  const floatCount = Math.floor((buffer.byteLength - alignedDataOffset) / 4);
  const expected = meta.gridHeader.nx * meta.gridHeader.ny * meta.gridHeader.nz * 7;
  if (floatCount < expected) {
    throw new Error(`Invalid AF3D grid size: expected ${expected} floats, got ${floatCount}.`);
  }
  const data = new Float32Array(buffer, alignedDataOffset, expected);
  return {
    meta,
    grid: {
      ...meta.gridHeader,
      data,
    },
  };
}

export function packHeatmapRequestBinary(
  meta: SurfaceHeatmapMeta,
  positions: Float32Array,
  normals: Float32Array
): ArrayBuffer {
  const metaBytes = new TextEncoder().encode(JSON.stringify(meta));
  const headerBytes = 12;
  const alignedPosOffset = Math.ceil((headerBytes + metaBytes.byteLength) / 4) * 4;
  const totalBytes = alignedPosOffset + positions.byteLength + normals.byteLength;
  const buf = new ArrayBuffer(totalBytes);
  const view = new DataView(buf);
  view.setUint32(0, MAGIC_AFHM, true);
  view.setUint32(4, 1, true);
  view.setUint32(8, metaBytes.byteLength, true);
  new Uint8Array(buf, headerBytes, metaBytes.byteLength).set(metaBytes);
  new Float32Array(buf, alignedPosOffset, positions.length).set(positions);
  new Float32Array(buf, alignedPosOffset + positions.byteLength, normals.length).set(normals);
  return buf;
}

export function unpackHeatmapRequestBinary(buffer: ArrayBuffer): {
  meta: SurfaceHeatmapMeta;
  positions: Float32Array;
  normals: Float32Array;
} {
  if (buffer.byteLength < 16) {
    throw new Error('Invalid AFHM heatmap request (truncated header).');
  }
  const view = new DataView(buffer);
  if (view.getUint32(0, true) !== MAGIC_AFHM) {
    throw new Error('Invalid AFHM magic header.');
  }
  const metaLength = view.getUint32(8, true);
  const headerBytes = 12;
  const alignedOffset = Math.ceil((headerBytes + metaLength) / 4) * 4;
  if (alignedOffset > buffer.byteLength) {
    throw new Error('Corrupt AFHM metadata length.');
  }
  const meta = JSON.parse(
    new TextDecoder().decode(new Uint8Array(buffer, headerBytes, metaLength))
  ) as SurfaceHeatmapMeta;
  const floatLen = Math.floor((buffer.byteLength - alignedOffset) / 4);
  const expected = meta.vertexCount * 3;
  if (meta.vertexCount <= 0) {
    throw new Error('AFHM vertexCount must be positive.');
  }
  if (floatLen === 0 && meta.meshKey) {
    return {
      meta,
      positions: new Float32Array(0),
      normals: new Float32Array(0),
    };
  }
  if (floatLen < expected * 2) {
    throw new Error('AFHM vertex position/normal buffer size mismatch.');
  }
  const positions = new Float32Array(buffer, alignedOffset, expected);
  const normals = new Float32Array(buffer, alignedOffset + expected * 4, expected);
  return { meta, positions, normals };
}

export function packHeatmapColorsBinary(colors: Float32Array): ArrayBuffer {
  const buf = new ArrayBuffer(8 + colors.byteLength);
  const view = new DataView(buf);
  view.setUint32(0, MAGIC_AFHC, true);
  view.setUint32(4, Math.floor(colors.length / 3), true);
  new Float32Array(buf, 8, colors.length).set(colors);
  return buf;
}

export function packHeatmapColorsU8Binary(colors: Uint8Array): ArrayBuffer {
  const buf = new ArrayBuffer(8 + colors.byteLength);
  const view = new DataView(buf);
  view.setUint32(0, MAGIC_AFH8, true);
  view.setUint32(4, Math.floor(colors.length / 3), true);
  new Uint8Array(buf, 8, colors.length).set(colors);
  return buf;
}

export function unpackHeatmapColorsBinary(buffer: ArrayBuffer): Float32Array {
  if (buffer.byteLength < 8) {
    throw new Error('Invalid AFHC heatmap response.');
  }
  const view = new DataView(buffer);
  if (view.getUint32(0, true) !== MAGIC_AFHC) {
    throw new Error('Invalid AFHC magic header.');
  }
  const vertCount = view.getUint32(4, true);
  const expectedFloats = vertCount * 3;
  if (buffer.byteLength < 8 + expectedFloats * 4) {
    throw new Error('Truncated AFHC color buffer.');
  }
  return new Float32Array(buffer, 8, expectedFloats);
}

export function unpackHeatmapColorsAnyBinary(buffer: ArrayBuffer): {
  format: 'f32' | 'u8';
  data: Float32Array | Uint8Array;
} {
  if (buffer.byteLength < 8) {
    throw new Error('Invalid heatmap response.');
  }
  const view = new DataView(buffer);
  const magic = view.getUint32(0, true);
  const vertCount = view.getUint32(4, true);
  const expected = vertCount * 3;
  if (magic === MAGIC_AFH8) {
    if (buffer.byteLength < 8 + expected) {
      throw new Error('Truncated AFH8 color buffer.');
    }
    return {
      format: 'u8',
      data: new Uint8Array(buffer, 8, expected),
    };
  }
  if (magic === MAGIC_AFHC) {
    if (buffer.byteLength < 8 + expected * 4) {
      throw new Error('Truncated AFHC color buffer.');
    }
    return {
      format: 'f32',
      data: new Float32Array(buffer, 8, expected),
    };
  }
  throw new Error('Invalid heatmap magic header.');
}

// ---------------------------------------------------------------------------
// Zero-Allocation 60 FPS Client Eulerian Grid Sampler & RK2 Particle Advector
// ---------------------------------------------------------------------------

export interface GridSampleOut {
  u: number;
  v: number;
  w: number;
  speed: number;
  pressureCoeffClamped: number;
  vorticity: number;
  isSeparated: boolean;
  sdfDist: number;
}

const STRIDE = 7;

export function sampleEulerianGrid(
  grid: EulerianGrid3D,
  x: number,
  y: number,
  z: number,
  out: GridSampleOut
): void {
  const { nx, ny, nz, minX, maxX, minY, maxY, minZ, maxZ, vInf, data } = grid;
  const spanX = Math.max(1e-5, maxX - minX);
  const spanY = Math.max(1e-5, maxY - minY);
  const spanZ = Math.max(1e-5, maxZ - minZ);

  const fx = Math.max(0, Math.min(nx - 1.001, ((x - minX) / spanX) * (nx - 1)));
  const fy = Math.max(0, Math.min(ny - 1.001, ((y - minY) / spanY) * (ny - 1)));
  const fz = Math.max(0, Math.min(nz - 1.001, ((z - minZ) / spanZ) * (nz - 1)));

  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const z0 = Math.floor(fz);
  const tx = fx - x0;
  const ty = fy - y0;
  const tz = fz - z0;

  const strideY = nx * STRIDE;
  const strideZ = ny * strideY;
  const base = z0 * strideZ + y0 * strideY + x0 * STRIDE;

  const i000 = base;
  const i100 = base + STRIDE;
  const i010 = base + strideY;
  const i110 = base + strideY + STRIDE;
  const i001 = base + strideZ;
  const i101 = base + strideZ + STRIDE;
  const i011 = base + strideZ + strideY;
  const i111 = base + strideZ + strideY + STRIDE;

  const w000 = (1 - tx) * (1 - ty) * (1 - tz);
  const w100 = tx * (1 - ty) * (1 - tz);
  const w010 = (1 - tx) * ty * (1 - tz);
  const w110 = tx * ty * (1 - tz);
  const w001 = (1 - tx) * (1 - ty) * tz;
  const w101 = tx * (1 - ty) * tz;
  const w011 = (1 - tx) * ty * tz;
  const w111 = tx * ty * tz;

  const u =
    data[i000] * w000 +
    data[i100] * w100 +
    data[i010] * w010 +
    data[i110] * w110 +
    data[i001] * w001 +
    data[i101] * w101 +
    data[i011] * w011 +
    data[i111] * w111;

  const v =
    data[i000 + 1] * w000 +
    data[i100 + 1] * w100 +
    data[i010 + 1] * w010 +
    data[i110 + 1] * w110 +
    data[i001 + 1] * w001 +
    data[i101 + 1] * w101 +
    data[i011 + 1] * w011 +
    data[i111 + 1] * w111;

  const w =
    data[i000 + 2] * w000 +
    data[i100 + 2] * w100 +
    data[i010 + 2] * w010 +
    data[i110 + 2] * w110 +
    data[i001 + 2] * w001 +
    data[i101 + 2] * w101 +
    data[i011 + 2] * w011 +
    data[i111 + 2] * w111;

  const cpClamped =
    data[i000 + 3] * w000 +
    data[i100 + 3] * w100 +
    data[i010 + 3] * w010 +
    data[i110 + 3] * w110 +
    data[i001 + 3] * w001 +
    data[i101 + 3] * w101 +
    data[i011 + 3] * w011 +
    data[i111 + 3] * w111;

  const vort =
    data[i000 + 4] * w000 +
    data[i100 + 4] * w100 +
    data[i010 + 4] * w010 +
    data[i110 + 4] * w110 +
    data[i001 + 4] * w001 +
    data[i101 + 4] * w101 +
    data[i011 + 4] * w011 +
    data[i111 + 4] * w111;

  const sep =
    data[i000 + 5] * w000 +
    data[i100 + 5] * w100 +
    data[i010 + 5] * w010 +
    data[i110 + 5] * w110 +
    data[i001 + 5] * w001 +
    data[i101 + 5] * w101 +
    data[i011 + 5] * w011 +
    data[i111 + 5] * w111;

  const sdfDist =
    data[i000 + 6] * w000 +
    data[i100 + 6] * w100 +
    data[i010 + 6] * w010 +
    data[i110 + 6] * w110 +
    data[i001 + 6] * w001 +
    data[i101 + 6] * w101 +
    data[i011 + 6] * w011 +
    data[i111 + 6] * w111;

  // Outside grid bounds blend smoothly back to freestream
  const outsideX = x < minX || x > maxX;
  const outsideY = y < minY || y > maxY;
  const outsideZ = z < minZ || z > maxZ;
  if (outsideX || outsideY || outsideZ) {
    out.u = x < minX ? vInf : u;
    out.v = v * 0.6;
    out.w = w * 0.6;
  } else {
    out.u = u;
    out.v = v;
    out.w = w;
  }
  out.speed = Math.hypot(out.u, out.v, out.w);
  out.pressureCoeffClamped = cpClamped;
  out.vorticity = vort;
  out.isSeparated = sep >= 0.45;
  out.sdfDist = sdfDist;
}

export function sampleEulerianSdfDist(grid: EulerianGrid3D, x: number, y: number, z: number): number {
  const { nx, ny, nz, minX, maxX, minY, maxY, minZ, maxZ, data } = grid;
  if (x < minX || x > maxX || y < minY || y > maxY || z < minZ || z > maxZ) return 10;
  const fx = Math.max(0, Math.min(nx - 1.001, ((x - minX) / Math.max(1e-5, maxX - minX)) * (nx - 1)));
  const fy = Math.max(0, Math.min(ny - 1.001, ((y - minY) / Math.max(1e-5, maxY - minY)) * (ny - 1)));
  const fz = Math.max(0, Math.min(nz - 1.001, ((z - minZ) / Math.max(1e-5, maxZ - minZ)) * (nz - 1)));
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const z0 = Math.floor(fz);
  const tx = fx - x0;
  const ty = fy - y0;
  const tz = fz - z0;
  const strideY = nx * STRIDE;
  const strideZ = ny * strideY;
  const base = z0 * strideZ + y0 * strideY + x0 * STRIDE + 6;
  const d000 = data[base];
  const d100 = data[base + STRIDE];
  const d010 = data[base + strideY];
  const d110 = data[base + strideY + STRIDE];
  const d001 = data[base + strideZ];
  const d101 = data[base + strideZ + STRIDE];
  const d011 = data[base + strideZ + strideY];
  const d111 = data[base + strideZ + strideY + STRIDE];
  const c00 = d000 + (d100 - d000) * tx;
  const c10 = d010 + (d110 - d010) * tx;
  const c01 = d001 + (d101 - d001) * tx;
  const c11 = d011 + (d111 - d011) * tx;
  const c0 = c00 + (c10 - c00) * ty;
  const c1 = c01 + (c11 - c01) * ty;
  return c0 + (c1 - c0) * tz;
}

const _rkSample: GridSampleOut = {
  u: 1,
  v: 0,
  w: 0,
  speed: 1,
  pressureCoeffClamped: 0,
  vorticity: 0,
  isSeparated: false,
  sdfDist: 10,
};

export function stepParticleOnGridRK2(
  px: number,
  py: number,
  pz: number,
  grid: EulerianGrid3D,
  dtTotal: number,
  dsMax: number,
  outPos: { x: number; y: number; z: number },
  outVel: GridSampleOut
): void {
  const dxStep = (grid.maxX - grid.minX) / Math.max(1, grid.nx - 1);
  const dyStep = (grid.maxY - grid.minY) / Math.max(1, grid.ny - 1);
  const dzStep = (grid.maxZ - grid.minZ) / Math.max(1, grid.nz - 1);
  const minClearance = 0.08;

  let cx = px;
  let cy = py;
  let cz = pz;

  sampleEulerianGrid(grid, cx, cy, cz, _rkSample);
  const estDisp = Math.max(0.01, _rkSample.speed * dtTotal);
  const subSteps = Math.max(2, Math.min(5, Math.ceil(estDisp / Math.max(0.02, dsMax))));
  const subDt = dtTotal / subSteps;

  for (let s = 0; s < subSteps; s++) {
    sampleEulerianGrid(grid, cx, cy, cz, _rkSample);
    const u1 = _rkSample.u;
    const v1 = _rkSample.v;
    const w1 = _rkSample.w;

    const mx = cx + u1 * (0.5 * subDt);
    const my = cy + v1 * (0.5 * subDt);
    const mz = cz + w1 * (0.5 * subDt);

    sampleEulerianGrid(grid, mx, my, mz, _rkSample);
    cx += _rkSample.u * subDt;
    cy += _rkSample.v * subDt;
    cz += _rkSample.w * subDt;

    const d = sampleEulerianSdfDist(grid, cx, cy, cz);
    if (d < minClearance) {
      let nxG = sampleEulerianSdfDist(grid, cx + dxStep * 0.6, cy, cz) - sampleEulerianSdfDist(grid, cx - dxStep * 0.6, cy, cz);
      let nyG = sampleEulerianSdfDist(grid, cx, cy + dyStep * 0.6, cz) - sampleEulerianSdfDist(grid, cx, cy - dyStep * 0.6, cz);
      let nzG = sampleEulerianSdfDist(grid, cx, cy, cz + dzStep * 0.6) - sampleEulerianSdfDist(grid, cx, cy, cz - dzStep * 0.6);
      const nLen = Math.hypot(nxG, nyG, nzG);
      if (nLen > 1e-5) {
        nxG /= nLen;
        nyG /= nLen;
        nzG /= nLen;
      } else {
        nxG = 0;
        nyG = cy >= 0 ? 1 : -1;
        nzG = 0;
      }
      const push = minClearance - d + 0.015;
      cx += nxG * push;
      cy += nyG * push;
      cz += nzG * push;
    }
  }

  sampleEulerianGrid(grid, cx, cy, cz, outVel);
  outPos.x = cx;
  outPos.y = cy;
  outPos.z = cz;
}
