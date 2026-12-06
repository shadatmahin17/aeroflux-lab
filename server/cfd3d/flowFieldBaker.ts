import { createHash } from 'node:crypto';
import type {
  DynamicEmitterFrame,
  FlowField3DMeta,
  FlowField3DRequest,
  ProceduralMeshRequest,
  ProceduralMeshResponse,
  QuiverArrow3D,
  StreamlineRibbon3D,
  SurfaceHeatmapMeta,
} from '../../src/shared/cfdContracts.ts';
import {
  packFlowField3DBinary,
  packHeatmapColorsBinary,
  packHeatmapColorsU8Binary,
} from '../../src/shared/cfdContracts.ts';
import {
  getAircraft3DModelFromSpec,
  normalizeProceduralMeshToTunnel,
  proceduralMeshToTriangleSoup,
} from './aircraft3DGeometry.ts';
import {
  AircraftSurfaceField,
  type SpanSectionInfo,
  type SurfaceSample,
} from './AircraftSurfaceField.ts';
import {
  DEFAULT_LAYER_GAP,
  FluidDynamics3D,
  type Fluid3DParams,
  MAX_UNIFIED_FILAMENTS,
  type PreparedFluidField3D,
  type Velocity3DResult,
} from './FluidDynamics3D.ts';
import { MeshBvhCollider } from './MeshBvhCollider.ts';
import {
  getOrientedGlbTriangles,
  loadPresetGlbTriangles,
} from '../geometry/meshAnalyzer.ts';
import { ISA_CONSTANTS } from '../physics/aeroPhysics.ts';

interface CachedFieldEntry {
  surfaceField: AircraftSurfaceField | null;
  bvhCollider: MeshBvhCollider | null;
}

const MAX_FIELD_CACHE_ENTRIES = 24;
const fieldCache = new Map<string, CachedFieldEntry>();

const CYLINDER_RADIUS = 1.4;
const CYLINDER_HALF_HEIGHT = 3.8;

const GRID_NX = 56;
const GRID_NY = 28;
const GRID_NZ = 36;
const GRID_STRIDE = 7;

function putFieldCache(key: string, value: CachedFieldEntry): void {
  if (fieldCache.has(key)) {
    fieldCache.delete(key);
  }
  fieldCache.set(key, value);
  while (fieldCache.size > MAX_FIELD_CACHE_ENTRIES) {
    const oldestKey = fieldCache.keys().next().value;
    if (oldestKey === undefined) break;
    const evicted = fieldCache.get(oldestKey);
    fieldCache.delete(oldestKey);
    evicted?.surfaceField?.clear();
    evicted?.bvhCollider?.dispose();
  }
}

function hashCustomCoords(coords: [number, number][] | null | undefined): string {
  if (!coords || coords.length === 0) return 'none';
  return createHash('sha256').update(JSON.stringify(coords)).digest('hex').slice(0, 12);
}

async function getSurfaceAndCollider(req: FlowField3DRequest): Promise<CachedFieldEntry> {
  if (req.modelType === 'cylinder') {
    return { surfaceField: null, bvhCollider: null };
  }

  let cacheKey: string;
  if (req.modelType === 'custom_glb' && req.geometryHash) {
    const cal = req.calibration;
    cacheKey = `custom_glb:${req.geometryHash}:${cal?.noseAxis ?? '-X'}:${cal?.upAxis ?? '+Y'}:${Boolean(req.flipNose)}:${(req.yawDeg ?? 0).toFixed(2)}`;
  } else if (
    req.modelType === 'airliner' ||
    req.modelType === 'concorde' ||
    req.modelType === 'naca2412' ||
    req.modelType === 'f22'
  ) {
    cacheKey = `preset_glb:${req.modelType}`;
  } else if (req.modelType === 'custom_airfoil') {
    cacheKey = `proc:custom_airfoil:${req.flapsDeg.toFixed(1)}:${hashCustomCoords(req.customAirfoilCoords)}`;
  } else {
    cacheKey = `proc:${req.modelType}:${req.flapsDeg.toFixed(1)}`;
  }

  const cached = fieldCache.get(cacheKey);
  if (cached) {
    fieldCache.delete(cacheKey);
    fieldCache.set(cacheKey, cached);
    return cached;
  }

  let entry: CachedFieldEntry = { surfaceField: null, bvhCollider: null };

  if (req.modelType === 'custom_glb' && req.geometryHash) {
    const tris = getOrientedGlbTriangles(
      req.geometryHash,
      req.calibration,
      Boolean(req.flipNose),
      req.yawDeg ?? 0
    );
    if (tris) {
      const sf = AircraftSurfaceField.fromRawTriangles(tris.positions, tris.indices);
      const bvh = MeshBvhCollider.fromRawTriangles(tris.positions, tris.indices);
      entry = { surfaceField: sf, bvhCollider: bvh };
    }
  } else if (
    req.modelType === 'airliner' ||
    req.modelType === 'concorde' ||
    req.modelType === 'naca2412' ||
    req.modelType === 'f22'
  ) {
    const tris = await loadPresetGlbTriangles(req.modelType);
    if (tris) {
      const sf = AircraftSurfaceField.fromRawTriangles(tris.positions, tris.indices);
      const bvh = MeshBvhCollider.fromRawTriangles(tris.positions, tris.indices);
      entry = { surfaceField: sf, bvhCollider: bvh };
    }
  }

  if (!entry.surfaceField) {
    const rawMesh = getAircraft3DModelFromSpec({
      type: req.modelType,
      flapDeg: req.flapsDeg,
      aoaDeg: 0,
      airspeedKts: req.airspeed_kts,
      liftForceN: 0,
      customCoords: req.customAirfoilCoords ?? null,
    });
    const normMesh = normalizeProceduralMeshToTunnel(rawMesh, 10.0, 0.35);
    const soup = proceduralMeshToTriangleSoup(normMesh);
    const sf = AircraftSurfaceField.fromProceduralMesh(normMesh);
    const bvh = MeshBvhCollider.fromRawTriangles(soup.positions, soup.indices);
    entry = { surfaceField: sf, bvhCollider: bvh };
  }

  putFieldCache(cacheKey, entry);
  return entry;
}

function estimateSdfDistAtWorldPoint(
  wx: number,
  wy: number,
  wz: number,
  cosA: number,
  sinA: number,
  modelType: FlowField3DRequest['modelType'],
  sf: AircraftSurfaceField | null
): number {
  const bx = wx * cosA - wy * sinA;
  const by = wx * sinA + wy * cosA;
  const bz = wz;

  if (modelType === 'cylinder') {
    const rXZ = Math.sqrt(bx * bx + bz * bz);
    const dRadial = rXZ - CYLINDER_RADIUS;
    const dCap = Math.abs(by) - CYLINDER_HALF_HEIGHT;
    if (dCap <= 0 && dRadial <= 0) {
      return dRadial > dCap ? dRadial : dCap;
    }
    const rx = dRadial > 0 ? dRadial : 0;
    const ry = dCap > 0 ? dCap : 0;
    return Math.sqrt(rx * rx + ry * ry);
  }

  if (sf) {
    const d = sf.sampleDist(bx, by, bz);
    if (d !== null) {
      return d;
    }
    const dxBox = Math.max(0, sf.minX - bx, bx - sf.maxX);
    const dyBox = Math.max(0, sf.minY - by, by - sf.maxY);
    const dzBox = Math.max(0, -sf.halfSpan - bz, bz - sf.halfSpan);
    return Math.max(sf.dMin, Math.sqrt(dxBox * dxBox + dyBox * dyBox + dzBox * dzBox));
  }

  return 10.0;
}

function checkAbort(signal?: AbortSignal): void {
  if (signal?.aborted) {
    const err = new Error('3D CFD computation aborted by client disconnect or timeout');
    err.name = 'AbortError';
    throw err;
  }
}

function yieldEventLoop(): Promise<void> {
  return new Promise((resolve) => setImmediate(resolve));
}

function round4(val: number): number {
  return Math.round(val * 10000) / 10000;
}

interface CachedGridBundle {
  gridData: Float32Array;
  gridHeader: FlowField3DMeta['gridHeader'];
  emitterFrameBase: DynamicEmitterFrame;
  modelBounds: FlowField3DMeta['modelBounds'];
  flowProfile: FlowField3DMeta['flowProfile'];
  referenceSpanSection: FlowField3DMeta['referenceSpanSection'];
  quiverVectors: QuiverArrow3D[];
  vInf: number;
  noseX: number;
  halfSpan: number;
  isUnsteady: boolean;
}

const MAX_BAKED_GRID_CACHE = 24;
const bakedGridCache = new Map<string, CachedGridBundle>();

const MAX_BAKED_FLOW_CACHE = 24;
const bakedFlowCache = new Map<string, ArrayBuffer>();

function putGridCache(key: string, val: CachedGridBundle): void {
  if (bakedGridCache.has(key)) bakedGridCache.delete(key);
  bakedGridCache.set(key, val);
  while (bakedGridCache.size > MAX_BAKED_GRID_CACHE) {
    const oldest = bakedGridCache.keys().next().value;
    if (oldest === undefined) break;
    bakedGridCache.delete(oldest);
  }
}

function buildGridCacheKey(req: FlowField3DRequest): string {
  const cal = req.calibration;
  const calSig = cal
    ? `${cal.modelClass}:${cal.noseAxis}:${cal.upAxis}:${cal.wakeTurbulenceOnset.toFixed(2)}`
    : 'none';
  return [
    req.modelType,
    req.aoaDeg.toFixed(2),
    req.airspeed_kts.toFixed(1),
    req.mach.toFixed(3),
    req.altitude_ft.toFixed(0),
    req.flapsDeg.toFixed(1),
    (req.viscosity ?? 0.35).toFixed(3),
    req.isStalled ? '1' : '0',
    req.cl.toFixed(3),
    req.cd.toFixed(3),
    (req.rakeSpread ?? 1.0).toFixed(2),
    req.geometryHash ?? '',
    req.flipNose ? '1' : '0',
    (req.yawDeg ?? 0).toFixed(1),
    hashCustomCoords(req.customAirfoilCoords),
    calSig,
  ].join('|');
}

function buildFlowCacheKey(req: FlowField3DRequest): string {
  return [
    buildGridCacheKey(req),
    (req.layerGap ?? DEFAULT_LAYER_GAP).toFixed(2),
    (req.streamlineResolution ?? 1.0).toFixed(2),
    Math.round(req.streamlineCount ?? 18),
    req.includeStreamlines === false ? '0' : '1',
    req.includeQuiver ? '1' : '0',
    req.unifiedRake === false ? '0' : '1',
  ].join('|');
}

export async function bakeFlowField3D(
  req: FlowField3DRequest,
  signal?: AbortSignal
): Promise<ArrayBuffer> {
  checkAbort(signal);

  const flowCacheKey = buildFlowCacheKey(req);
  const cachedAb = bakedFlowCache.get(flowCacheKey);
  if (cachedAb) {
    bakedFlowCache.delete(flowCacheKey);
    bakedFlowCache.set(flowCacheKey, cachedAb);
    return cachedAb;
  }

  const { surfaceField, bvhCollider } = await getSurfaceAndCollider(req);
  checkAbort(signal);

  const fluidParams: Fluid3DParams = {
    modelType: req.modelType,
    aoaDeg: req.aoaDeg,
    airspeed_kts: req.airspeed_kts,
    mach: req.mach,
    altitude_ft: req.altitude_ft,
    flapsDeg: req.flapsDeg,
    viscosity: req.viscosity,
    isStalled: req.isStalled,
    cl: req.cl,
    cd: req.cd,
    timeSec: req.timeSec ?? 0,
    streamlineResolution: req.streamlineResolution ?? 1.0,
    surfaceField,
    bvhCollider,
    calibration: req.calibration ?? null,
  };

  const preparedField: PreparedFluidField3D = FluidDynamics3D.prepareField(fluidParams);
  const gridCacheKey = buildGridCacheKey(req);
  let gridBundle = bakedGridCache.get(gridCacheKey);
  let lastYieldMs = performance.now();

  if (gridBundle) {
    bakedGridCache.delete(gridCacheKey);
    bakedGridCache.set(gridCacheKey, gridBundle);
  } else {
    const emitterFrameBase: DynamicEmitterFrame = FluidDynamics3D.getDynamicEmitterFrame(
      surfaceField,
      req.rakeSpread ?? 1.0,
      1.0
    );
    const modelBounds = FluidDynamics3D.getModelBoundingBox(surfaceField, fluidParams);
    const flowProfile = FluidDynamics3D.analyzeModelFlowProfile(
      surfaceField,
      fluidParams,
      req.rakeSpread ?? 1.0
    );

    const airspeedMs = Math.max(0.5, req.airspeed_kts * ISA_CONSTANTS.KTS_TO_MS);
    const vInf = Math.max(0.4, (airspeedMs / 180.0554) * 1.2);
    const sinA = preparedField.sinA;
    const cosA = preparedField.cosA;

    const minX = Math.min(emitterFrameBase.xSpawn - 1.0, modelBounds.minX - 1.6 * modelBounds.lengthX, -12);
    const maxX = Math.max(emitterFrameBase.xRecycle + 2.0, modelBounds.maxX + 2.0 * modelBounds.lengthX, 16);
    const ySpan = Math.max(emitterFrameBase.yHalf * 2.4, modelBounds.halfY * 3.0, 4.5);
    const minY = emitterFrameBase.yMid - ySpan;
    const maxY = emitterFrameBase.yMid + ySpan;
    const zSpan = Math.max(emitterFrameBase.zHalf * 1.85, modelBounds.halfZ * 1.85, 7.5);
    const minZ = -zSpan;
    const maxZ = zSpan;

    const gridData = new Float32Array(GRID_NX * GRID_NY * GRID_NZ * GRID_STRIDE);
    const dx = (maxX - minX) / (GRID_NX - 1);
    const dy = (maxY - minY) / (GRID_NY - 1);
    const dz = (maxZ - minZ) / (GRID_NZ - 1);

    const probe = { x: 0, y: 0, z: 0 };
    const velOut: Velocity3DResult = {
      u: 0,
      v: 0,
      w: 0,
      speed: 0,
      cpIncompressible: 0,
      pressureCoeff: 0,
      pressureCoeffClamped: 0,
      vorticity: 0,
      isSeparated: false,
    };

    for (let gz = 0; gz < GRID_NZ; gz++) {
      if (gz > 0 && performance.now() - lastYieldMs >= 18) {
        await yieldEventLoop();
        lastYieldMs = performance.now();
      }
      checkAbort(signal);
      const wz = minZ + gz * dz;
      for (let gy = 0; gy < GRID_NY; gy++) {
        const wy = minY + gy * dy;
        for (let gx = 0; gx < GRID_NX; gx++) {
          const wx = minX + gx * dx;
          probe.x = wx;
          probe.y = wy;
          probe.z = wz;

          FluidDynamics3D.getVelocityPrepared(probe, preparedField, velOut);
          const sdfDist = estimateSdfDistAtWorldPoint(
            wx,
            wy,
            wz,
            cosA,
            sinA,
            req.modelType,
            surfaceField
          );

          const idx = ((gz * GRID_NY + gy) * GRID_NX + gx) * GRID_STRIDE;
          gridData[idx] = velOut.u;
          gridData[idx + 1] = velOut.v;
          gridData[idx + 2] = velOut.w;
          gridData[idx + 3] = velOut.pressureCoeffClamped;
          gridData[idx + 4] = velOut.vorticity;
          gridData[idx + 5] = velOut.isSeparated ? 1.0 : 0.0;
          gridData[idx + 6] = sdfDist;
        }
      }
    }

    let referenceSpanSection: FlowField3DMeta['referenceSpanSection'] = null;
    if (surfaceField) {
      const isWingOnly =
        req.modelType === 'naca0012' ||
        req.modelType === 'naca2412' ||
        req.modelType === 'validation_wing' ||
        req.modelType === 'custom_airfoil';
      const refZ = isWingOnly ? 0 : surfaceField.halfSpan * 0.42;
      const sec: SpanSectionInfo = {
        leX: -3,
        teX: 3,
        quarterChordX: -1.5,
        chord: 6,
        yMid: 0,
        thickness: 0.45,
      };
      if (surfaceField.getSpanSection(refZ, sec)) {
        referenceSpanSection = { ...sec };
      }
    }

    const quiverVectors: QuiverArrow3D[] = [];
    for (let x = -9; x <= 11; x += 2.5) {
      for (let y = -2.0; y <= 3.0; y += 1.25) {
        for (let z = -6.0; z <= 6.0; z += 3.0) {
          probe.x = x;
          probe.y = y;
          probe.z = z;
          FluidDynamics3D.getVelocityPrepared(probe, preparedField, velOut);
          quiverVectors.push({
            x,
            y,
            z,
            u: round4(velOut.u),
            v: round4(velOut.v),
            w: round4(velOut.w),
            speed: round4(velOut.speed),
          });
        }
      }
    }

    const cal = req.calibration;
    const isBluffWake =
      cal &&
      ((cal.modelClass === 'bluff_body' && cal.wakeTurbulenceOnset >= 0.25) ||
        (cal.modelClass === 'car' && cal.wakeTurbulenceOnset >= 0.35));
    const isUnsteady = req.isStalled || req.modelType === 'cylinder' || Boolean(isBluffWake);

    gridBundle = {
      gridData,
      gridHeader: {
        nx: GRID_NX,
        ny: GRID_NY,
        nz: GRID_NZ,
        minX,
        maxX,
        minY,
        maxY,
        minZ,
        maxZ,
        aoaDeg: req.aoaDeg,
        vInf,
      },
      emitterFrameBase,
      modelBounds,
      flowProfile,
      referenceSpanSection,
      quiverVectors,
      vInf,
      noseX: surfaceField ? surfaceField.minX : -6.7,
      halfSpan: surfaceField ? surfaceField.halfSpan : req.modelType === 'cylinder' ? 1.4 : 6.0,
      isUnsteady,
    };
    putGridCache(gridCacheKey, gridBundle);
  }

  const resScale = Math.max(0.5, Math.min(3.0, req.streamlineResolution ?? 1.0));
  const emitterFrame: DynamicEmitterFrame = {
    ...gridBundle.emitterFrameBase,
    dsMax: Math.max(0.018, (0.03 * gridBundle.emitterFrameBase.chordRef) / resScale),
  };

  const streamlines: StreamlineRibbon3D[] = [];
  if (req.includeStreamlines !== false) {
    const useUnified = req.unifiedRake !== false;
    const clampedRes = Math.max(0.5, Math.min(2.0, req.streamlineResolution ?? 1.0));
    const requestedLines = Math.min(64, Math.max(4, Math.round(req.streamlineCount ?? 18)));
    const unifiedCap = Math.min(MAX_UNIFIED_FILAMENTS, Math.max(25, requestedLines * 2));

    const seeds = useUnified
      ? FluidDynamics3D.buildUnifiedRakeSeeds(gridBundle.modelBounds, fluidParams, {
          layerGap: req.layerGap ?? DEFAULT_LAYER_GAP,
          rakeSpread: req.rakeSpread ?? 1.0,
          maxFilaments: req.streamlineCount !== undefined ? unifiedCap : 55,
        })
      : FluidDynamics3D.buildSmokeRakeSeeds(
          surfaceField,
          fluidParams,
          req.rakeSpread ?? 1.0,
          req.smokeDensity ?? 0.8,
          Math.min(48, requestedLines)
        );

    const maxSteps = useUnified
      ? Math.min(159, Math.round(135 * Math.min(1.18, clampedRes)))
      : Math.round(92 * clampedRes);

    const xWakeEnd = gridBundle.modelBounds.maxX + Math.max(7.5, 1.8 * gridBundle.modelBounds.lengthX);
    const xSpawnSpan = gridBundle.modelBounds.minX - 1.5 * Math.max(0.8, gridBundle.modelBounds.lengthX);
    const desiredSpan = Math.max(18.0, xWakeEnd - xSpawnSpan);
    const stepDs = useUnified
      ? Math.max(0.14, Math.max(desiredSpan / maxSteps, 0.24 / clampedRes))
      : Math.max(0.16, 0.28 / clampedRes);

    const seedVelOut: Velocity3DResult = {
      u: 0,
      v: 0,
      w: 0,
      speed: 0,
      cpIncompressible: 0,
      pressureCoeff: 0,
      pressureCoeffClamped: 0,
      vorticity: 0,
      isSeparated: false,
    };

    for (let si = 0; si < seeds.length; si++) {
      if (si > 0 && performance.now() - lastYieldMs >= 18) {
        await yieldEventLoop();
        lastYieldMs = performance.now();
      }
      checkAbort(signal);
      const seed = seeds[si];
      const traced = FluidDynamics3D.traceStreamline(
        seed,
        fluidParams,
        maxSteps,
        stepDs,
        preparedField
      );
      if (traced.length < 2) continue;

      FluidDynamics3D.getVelocityPrepared(seed, preparedField, seedVelOut);
      const pts: StreamlineRibbon3D['points'] = [
        {
          x: round4(seed.x),
          y: round4(seed.y),
          z: round4(seed.z),
          speed: round4(seedVelOut.speed),
          pressureCoeff: round4(seedVelOut.pressureCoeff),
          pressureCoeffClamped: round4(seedVelOut.pressureCoeffClamped),
          vorticity: round4(seedVelOut.vorticity),
          isSeparated: seedVelOut.isSeparated,
        },
      ];
      const maxPts = Math.min(159, traced.length);
      for (let ti = 0; ti < maxPts; ti++) {
        const pt = traced[ti];
        pts.push({
          x: round4(pt.x),
          y: round4(pt.y),
          z: round4(pt.z),
          speed: round4(pt.speed),
          pressureCoeff: round4(pt.pressureCoeff),
          pressureCoeffClamped: round4(pt.pressureCoeffClamped),
          vorticity: round4(pt.vorticity),
          isSeparated: pt.isSeparated,
        });
      }
      streamlines.push({
        role: seed.role,
        points: pts,
      });
    }
  }

  const meta: FlowField3DMeta = {
    solverModel: FluidDynamics3D.SOLVER_MODEL,
    vInf: gridBundle.vInf,
    noseX: gridBundle.noseX,
    halfSpan: gridBundle.halfSpan,
    isUnsteady: gridBundle.isUnsteady,
    emitterFrame,
    modelBounds: gridBundle.modelBounds,
    flowProfile: gridBundle.flowProfile,
    referenceSpanSection: gridBundle.referenceSpanSection,
    streamlines,
    quiverVectors: req.includeQuiver ? gridBundle.quiverVectors : [],
    gridHeader: gridBundle.gridHeader,
  };

  const packed = packFlowField3DBinary(meta, gridBundle.gridData);
  bakedFlowCache.set(flowCacheKey, packed);
  while (bakedFlowCache.size > MAX_BAKED_FLOW_CACHE) {
    const oldest = bakedFlowCache.keys().next().value;
    if (oldest === undefined) break;
    bakedFlowCache.delete(oldest);
  }
  return packed;
}

interface CachedHeatmapGeometry {
  positions: Float32Array;
  normals: Float32Array;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
}

const MAX_HEATMAP_GEO_CACHE = 12;
const heatmapGeoCache = new Map<string, CachedHeatmapGeometry>();

const MAX_HEATMAP_COLOR_CACHE = 24;
const heatmapColorCache = new Map<string, ArrayBuffer>();

export class SurfaceHeatmapGeometryMissError extends Error {
  public readonly meshKey: string;
  constructor(meshKey: string) {
    super(`Heatmap geometry cache miss for "${meshKey}"`);
    this.name = 'SurfaceHeatmapGeometryMissError';
    this.meshKey = meshKey;
  }
}

function putHeatmapGeoCache(key: string, val: CachedHeatmapGeometry): void {
  if (heatmapGeoCache.has(key)) heatmapGeoCache.delete(key);
  heatmapGeoCache.set(key, val);
  while (heatmapGeoCache.size > MAX_HEATMAP_GEO_CACHE) {
    const oldest = heatmapGeoCache.keys().next().value;
    if (oldest !== undefined) heatmapGeoCache.delete(oldest);
    else break;
  }
}

function putHeatmapColorCache(key: string, val: ArrayBuffer): void {
  if (heatmapColorCache.has(key)) heatmapColorCache.delete(key);
  heatmapColorCache.set(key, val);
  while (heatmapColorCache.size > MAX_HEATMAP_COLOR_CACHE) {
    const oldest = heatmapColorCache.keys().next().value;
    if (oldest !== undefined) heatmapColorCache.delete(oldest);
    else break;
  }
}

function smoothstepJS(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0 || 1)));
  return t * t * (3 - 2 * t);
}

// Exact 5-stop perceptual Cp colormap matching the HUD legend:
// -2.5 (Royal Blue) -> -1.31 (Cyan) -> -0.05 (Emerald) -> +0.475 (Amber) -> +1.0 (Crimson Red)
const CP_STOPS_T = [0.0, 0.34, 0.70, 0.85, 1.0] as const;
const CP_STOPS_RGB: readonly [number, number, number][] = [
  [0.145, 0.388, 0.922], // #2563eb (-2.5 suction crest)
  [0.133, 0.827, 0.933], // #22d3ee (-1.31 strong suction)
  [0.204, 0.827, 0.600], // #34d399 (0.0 neutral freestream)
  [0.984, 0.749, 0.141], // #fbbf24 (+0.475 compression)
  [0.863, 0.149, 0.149], // #dc2626 (+1.0 stagnation)
];

function cpToRgbFloat(cp: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, (cp + 2.5) / 3.5));
  for (let s = 0; s < CP_STOPS_T.length - 1; s++) {
    const t0 = CP_STOPS_T[s];
    const t1 = CP_STOPS_T[s + 1];
    if (t <= t1) {
      const u = (t - t0) / (t1 - t0);
      const c0 = CP_STOPS_RGB[s];
      const c1 = CP_STOPS_RGB[s + 1];
      return [
        c0[0] + (c1[0] - c0[0]) * u,
        c0[1] + (c1[1] - c0[1]) * u,
        c0[2] + (c1[2] - c0[2]) * u,
      ];
    }
  }
  return [CP_STOPS_RGB[4][0], CP_STOPS_RGB[4][1], CP_STOPS_RGB[4][2]];
}

/**
 * Computes per-vertex surface CFD pressure Cp RGB colors on the backend from body-space
 * coordinates & normals, AoA, CL, Mach, flaps, and stall state. Supports server-side
 * LRU geometry/color caching and compact 8-bit AFH8 output for instant mode transitions.
 */
export function computeSurfaceHeatmapColors(
  meta: SurfaceHeatmapMeta,
  positionsIn: Float32Array,
  normalsIn: Float32Array
): ArrayBuffer {
  const format = meta.colorFormat === 'u8' ? 'u8' : 'f32';
  const meshKey = meta.meshKey;

  if (meshKey) {
    const colorCacheKey = `${meshKey}|${meta.modelType}|${meta.aoaDeg.toFixed(2)}|${meta.cl.toFixed(3)}|${meta.mach.toFixed(2)}|${(meta.flapsDeg ?? 0).toFixed(1)}|${meta.isStalled ? 1 : 0}|${format}`;
    const cachedColor = heatmapColorCache.get(colorCacheKey);
    if (cachedColor) {
      return cachedColor;
    }
  }

  let positions = positionsIn;
  let normals = normalsIn;
  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;

  if (positions.length === 0 && normals.length === 0) {
    if (!meshKey) {
      throw new Error('Missing vertex positions/normals without meshKey.');
    }
    const cachedGeo = heatmapGeoCache.get(meshKey);
    if (!cachedGeo) {
      throw new SurfaceHeatmapGeometryMissError(meshKey);
    }
    positions = cachedGeo.positions;
    normals = cachedGeo.normals;
    minX = cachedGeo.minX;
    maxX = cachedGeo.maxX;
    minY = cachedGeo.minY;
    maxY = cachedGeo.maxY;
    minZ = cachedGeo.minZ;
    maxZ = cachedGeo.maxZ;
  } else {
    const rawVerts = Math.min(meta.vertexCount, Math.floor(positions.length / 3));
    for (let i = 0; i < rawVerts; i++) {
      const idx = i * 3;
      const px = positions[idx];
      const py = positions[idx + 1];
      const pz = positions[idx + 2];
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
      if (pz < minZ) minZ = pz;
      if (pz > maxZ) maxZ = pz;
    }
    if (!Number.isFinite(minX)) {
      minX = -5; maxX = 5; minY = -1; maxY = 1; minZ = -4; maxZ = 4;
    }
    if (meshKey) {
      // Copy incoming subarrays before caching so caller buffers can be collected cleanly
      putHeatmapGeoCache(meshKey, {
        positions: new Float32Array(positions),
        normals: new Float32Array(normals),
        minX,
        maxX,
        minY,
        maxY,
        minZ,
        maxZ,
      });
    }
  }

  const count = Math.min(
    meta.vertexCount,
    Math.floor(positions.length / 3),
    Math.floor(normals.length / 3)
  );
  const lenX = Math.max(0.5, maxX - minX);
  const halfZ = Math.max(0.25, Math.abs(minZ), Math.abs(maxZ));

  // World wind is (+1, 0, 0). AircraftGroup pitches nose (-X) up (+Y) via rotation.z = -aoaRad,
  // so inverse-rotating world wind into aircraft body coordinates gives (+cos(aoa), +sin(aoa), 0).
  const aoaRad = (meta.aoaDeg * Math.PI) / 180;
  const wx = Math.cos(aoaRad);
  const wy = Math.sin(aoaRad);

  const mach = Math.max(0, meta.mach);
  const pgScale =
    mach < 0.92
      ? Math.min(1.85, 1 / Math.sqrt(Math.max(0.24, 1 - mach * mach)))
      : Math.min(1.75, 1.4 / Math.sqrt(Math.max(0.32, Math.abs(mach * mach - 1) + 0.36)));

  const isStalled = meta.isStalled ?? (Math.abs(meta.aoaDeg) >= 16.5 && meta.cl < 1.3);
  const isCylinder = meta.modelType === 'cylinder';
  const isWingOnly =
    meta.modelType === 'naca0012' ||
    meta.modelType === 'naca2412' ||
    meta.modelType === 'validation_wing' ||
    meta.modelType === 'custom_airfoil';

  const flapsNorm = Math.max(0, Math.min(1.2, (meta.flapsDeg ?? 0) / 40));
  const clMag = Math.abs(meta.cl);
  const clSign = meta.cl >= 0 ? 1 : -1;

  const outF32 = format === 'f32' ? new Float32Array(count * 3) : null;
  const outU8 = format === 'u8' ? new Uint8Array(count * 3) : null;

  for (let i = 0; i < count; i++) {
    const idx = i * 3;
    const px = positions[idx];
    const pz = positions[idx + 2];

    let nx = normals[idx];
    let ny = normals[idx + 1];
    let nz = normals[idx + 2];
    const nLen = Math.hypot(nx, ny, nz);
    if (nLen > 1e-6) {
      nx /= nLen;
      ny /= nLen;
      nz /= nLen;
    } else {
      nx = 0;
      ny = 1;
      nz = 0;
    }

    const windDot = -(nx * wx + ny * wy); // +1 facing wind head-on, -1 facing aft wake
    const xFrac = Math.max(0, Math.min(1, (px - minX) / lenX));
    const zFrac = Math.max(0, Math.min(1, Math.abs(pz) / halfZ));

    let cp = 0;
    if (isCylinder) {
      if (windDot >= 0.02) {
        cp = -1.75 + 2.75 * Math.pow(windDot, 1.85);
      } else {
        cp = -0.82 - 0.88 * Math.exp(windDot * 4.5);
      }
      cp *= Math.min(1.35, 0.85 + 0.15 * pgScale);
    } else {
      const spanLoad = Math.sqrt(Math.max(0.08, 1 - 0.9 * zFrac * zFrac));
      const crestCenter = isWingOnly ? 0.16 : zFrac > 0.14 ? 0.42 : 0.22;
      const crestWidth = isWingOnly ? 0.23 : 0.27;
      const crestEnv = Math.exp(-Math.pow((xFrac - crestCenter) / crestWidth, 2));
      const teRecovery = smoothstepJS(0.75, 1.0, xFrac) * 0.24;

      // Forward stagnation & windward ram compression (+1.0 max)
      const stagComponent =
        windDot > 0.02 ? Math.pow(windDot, 1.35) * (0.94 + 0.14 * Math.min(2.0, mach)) : 0;

      // Signed vertical alignment relative to lift direction (+1 on suction side, -1 on pressure side)
      const suctionFace = ny * clSign;
      const baseThicknessSuction =
        Math.abs(ny) > 0.15 ? -0.24 * Math.abs(ny) * (0.4 + 0.6 * crestEnv) : 0;

      if (isStalled && suctionFace > 0.08 && xFrac > 0.18) {
        // Separated upper-surface wake plateau after stall onset
        const wakeRipple = 0.15 * Math.sin(xFrac * 22.0) * Math.cos(zFrac * 14.0);
        cp = -0.38 + wakeRipple + stagComponent * 0.35;
      } else {
        const liftDrive =
          clMag * (0.58 + 1.18 * crestEnv) * spanLoad * Math.min(1.55, 0.65 + 0.35 * pgScale);

        let bernoulliCp = baseThicknessSuction;
        if (suctionFace > 0.04) {
          bernoulliCp -= suctionFace * liftDrive;
        } else if (suctionFace < -0.04) {
          bernoulliCp += (-suctionFace) * liftDrive * 0.42;
        }

        // Flap aft-chord loading
        if (flapsNorm > 0.01 && xFrac > 0.56) {
          const flapEnv = Math.exp(-Math.pow((xFrac - 0.72) / 0.14, 2));
          bernoulliCp -= suctionFace * flapsNorm * 0.85 * flapEnv * spanLoad;
        }

        // Nose/leading-edge stagnation blends over local Bernoulli profile
        const stagBlend = smoothstepJS(0.12, 0.72, windDot);
        cp = bernoulliCp * (1 - 0.65 * stagBlend) + stagComponent + teRecovery;
      }
    }

    const clampedCp = Math.max(-2.5, Math.min(1.0, cp));
    const [r, g, b] = cpToRgbFloat(clampedCp);
    if (outU8) {
      outU8[idx] = Math.round(r * 255);
      outU8[idx + 1] = Math.round(g * 255);
      outU8[idx + 2] = Math.round(b * 255);
    } else if (outF32) {
      outF32[idx] = r;
      outF32[idx + 1] = g;
      outF32[idx + 2] = b;
    }
  }

  const packed = outU8
    ? packHeatmapColorsU8Binary(outU8)
    : packHeatmapColorsBinary(outF32!);

  if (meshKey) {
    const colorCacheKey = `${meshKey}|${meta.modelType}|${meta.aoaDeg.toFixed(2)}|${meta.cl.toFixed(3)}|${meta.mach.toFixed(2)}|${(meta.flapsDeg ?? 0).toFixed(1)}|${meta.isStalled ? 1 : 0}|${format}`;
    putHeatmapColorCache(colorCacheKey, packed);
  }
  return packed;
}

/**
 * Generates procedural 3D aircraft/airfoil mesh vertices & faces server-side.
 */
export function buildProceduralMeshDto(req: ProceduralMeshRequest): ProceduralMeshResponse {
  const raw = getAircraft3DModelFromSpec({
    type: req.modelType,
    flapDeg: req.flapsDeg ?? 0,
    aoaDeg: req.aoaDeg ?? 0,
    airspeedKts: req.airspeedKts ?? 350,
    liftForceN: req.liftForceN ?? 0,
    customCoords: req.customAirfoilCoords ?? null,
  });

  const shouldNormalize = req.normalizeToTunnel !== false && req.modelType !== 'cylinder';
  const mesh = shouldNormalize ? normalizeProceduralMeshToTunnel(raw, 10.0, 0.35) : raw;

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  for (const v of mesh.vertices) {
    if (v.x < minX) minX = v.x;
    if (v.x > maxX) maxX = v.x;
    if (v.y < minY) minY = v.y;
    if (v.y > maxY) maxY = v.y;
    if (v.z < minZ) minZ = v.z;
    if (v.z > maxZ) maxZ = v.z;
  }

  return {
    modelType: req.modelType,
    name: mesh.name,
    vertices: mesh.vertices,
    faces: mesh.faces,
    exhaustPoints: mesh.exhaustPoints,
    bounds: {
      minX: Number.isFinite(minX) ? minX : -5,
      maxX: Number.isFinite(maxX) ? maxX : 5,
      minY: Number.isFinite(minY) ? minY : -1,
      maxY: Number.isFinite(maxY) ? maxY : 1,
      minZ: Number.isFinite(minZ) ? minZ : -5,
      maxZ: Number.isFinite(maxZ) ? maxZ : 5,
    },
  };
}
