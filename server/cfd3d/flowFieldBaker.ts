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
  sf: AircraftSurfaceField | null,
  sampleOut: SurfaceSample
): number {
  const bx = wx * cosA - wy * sinA;
  const by = wx * sinA + wy * cosA;
  const bz = wz;

  if (modelType === 'cylinder') {
    const rXZ = Math.hypot(bx, bz);
    const dRadial = rXZ - CYLINDER_RADIUS;
    const dCap = Math.abs(by) - CYLINDER_HALF_HEIGHT;
    if (dCap <= 0 && dRadial <= 0) {
      return Math.max(dRadial, dCap);
    }
    return Math.hypot(Math.max(0, dRadial), Math.max(0, dCap));
  }

  if (sf) {
    if (sf.sample(bx, by, bz, sampleOut)) {
      return sampleOut.dist;
    }
    const dxBox = Math.max(0, sf.minX - bx, bx - sf.maxX);
    const dyBox = Math.max(0, sf.minY - by, by - sf.maxY);
    const dzBox = Math.max(0, -sf.halfSpan - bz, bz - sf.halfSpan);
    return Math.max(sf.dMin, Math.hypot(dxBox, dyBox, dzBox));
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

const MAX_BAKED_FLOW_CACHE = 24;
const bakedFlowCache = new Map<string, ArrayBuffer>();

function buildFlowCacheKey(req: FlowField3DRequest): string {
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
    (req.layerGap ?? DEFAULT_LAYER_GAP).toFixed(2),
    (req.streamlineResolution ?? 1.0).toFixed(2),
    Math.round(req.streamlineCount ?? 18),
    req.includeStreamlines === false ? '0' : '1',
    req.includeQuiver ? '1' : '0',
    req.unifiedRake === false ? '0' : '1',
    req.geometryHash ?? '',
    req.flipNose ? '1' : '0',
    (req.yawDeg ?? 0).toFixed(1),
    hashCustomCoords(req.customAirfoilCoords),
    calSig,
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

  const emitterFrame: DynamicEmitterFrame = FluidDynamics3D.getDynamicEmitterFrame(
    surfaceField,
    req.rakeSpread ?? 1.0,
    req.streamlineResolution ?? 1.0
  );
  const modelBounds = FluidDynamics3D.getModelBoundingBox(surfaceField, fluidParams);
  const flowProfile = FluidDynamics3D.analyzeModelFlowProfile(
    surfaceField,
    fluidParams,
    req.rakeSpread ?? 1.0
  );

  const airspeedMs = Math.max(0.5, req.airspeed_kts * ISA_CONSTANTS.KTS_TO_MS);
  const vInf = Math.max(0.4, (airspeedMs / 180.0554) * 1.2);
  const aoaRad = (req.aoaDeg * Math.PI) / 180;
  const sinA = Math.sin(aoaRad);
  const cosA = Math.cos(aoaRad);

  const minX = Math.min(emitterFrame.xSpawn - 1.0, modelBounds.minX - 1.6 * modelBounds.lengthX, -12);
  const maxX = Math.max(emitterFrame.xRecycle + 2.0, modelBounds.maxX + 2.0 * modelBounds.lengthX, 16);
  const ySpan = Math.max(emitterFrame.yHalf * 2.4, modelBounds.halfY * 3.0, 4.5);
  const minY = emitterFrame.yMid - ySpan;
  const maxY = emitterFrame.yMid + ySpan;
  const zSpan = Math.max(emitterFrame.zHalf * 1.85, modelBounds.halfZ * 1.85, 7.5);
  const minZ = -zSpan;
  const maxZ = zSpan;

  const gridData = new Float32Array(GRID_NX * GRID_NY * GRID_NZ * GRID_STRIDE);
  const dx = (maxX - minX) / (GRID_NX - 1);
  const dy = (maxY - minY) / (GRID_NY - 1);
  const dz = (maxZ - minZ) / (GRID_NZ - 1);

  const surfSample: SurfaceSample = { dist: 10, nx: 0, ny: 1, nz: 0, inside: false };
  const probe = { x: 0, y: 0, z: 0 };

  for (let gz = 0; gz < GRID_NZ; gz++) {
    if (gz > 0 && gz % 6 === 0) {
      await yieldEventLoop();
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

        const vel = FluidDynamics3D.getVelocity(probe, fluidParams);
        const sdfDist = estimateSdfDistAtWorldPoint(
          wx,
          wy,
          wz,
          cosA,
          sinA,
          req.modelType,
          surfaceField,
          surfSample
        );

        const idx = ((gz * GRID_NY + gy) * GRID_NX + gx) * GRID_STRIDE;
        gridData[idx] = vel.u;
        gridData[idx + 1] = vel.v;
        gridData[idx + 2] = vel.w;
        gridData[idx + 3] = vel.pressureCoeffClamped;
        gridData[idx + 4] = vel.vorticity;
        gridData[idx + 5] = vel.isSeparated ? 1.0 : 0.0;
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

  const streamlines: StreamlineRibbon3D[] = [];
  if (req.includeStreamlines !== false) {
    const useUnified = req.unifiedRake !== false;
    const resScale = Math.max(0.5, Math.min(2.0, req.streamlineResolution ?? 1.0));
    const requestedLines = Math.min(64, Math.max(4, Math.round(req.streamlineCount ?? 18)));
    const unifiedCap = Math.min(MAX_UNIFIED_FILAMENTS, Math.max(25, requestedLines * 2));

    const seeds = useUnified
      ? FluidDynamics3D.buildUnifiedRakeSeeds(modelBounds, fluidParams, {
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
      ? Math.min(159, Math.round(135 * Math.min(1.18, resScale)))
      : Math.round(92 * resScale);

    const xWakeEnd = modelBounds.maxX + Math.max(7.5, 1.8 * modelBounds.lengthX);
    const xSpawnSpan = modelBounds.minX - 1.5 * Math.max(0.8, modelBounds.lengthX);
    const desiredSpan = Math.max(18.0, xWakeEnd - xSpawnSpan);
    const stepDs = useUnified
      ? Math.max(0.14, Math.max(desiredSpan / maxSteps, 0.24 / resScale))
      : Math.max(0.16, 0.28 / resScale);

    for (let si = 0; si < seeds.length; si++) {
      if (si > 0 && si % 6 === 0) {
        await yieldEventLoop();
      }
      checkAbort(signal);
      const seed = seeds[si];
      const traced = FluidDynamics3D.traceStreamline(seed, fluidParams, maxSteps, stepDs);
      if (traced.length < 2) continue;

      const vSeed = FluidDynamics3D.getVelocity(seed, fluidParams);
      streamlines.push({
        role: seed.role,
        points: [
          {
            x: seed.x,
            y: seed.y,
            z: seed.z,
            speed: vSeed.speed,
            pressureCoeff: vSeed.pressureCoeff,
            pressureCoeffClamped: vSeed.pressureCoeffClamped,
            vorticity: vSeed.vorticity,
            isSeparated: vSeed.isSeparated,
          },
          ...traced.slice(0, 159).map((pt) => ({
            x: pt.x,
            y: pt.y,
            z: pt.z,
            speed: pt.speed,
            pressureCoeff: pt.pressureCoeff,
            pressureCoeffClamped: pt.pressureCoeffClamped,
            vorticity: pt.vorticity,
            isSeparated: pt.isSeparated,
          })),
        ],
      });
    }
  }

  const quiverVectors: QuiverArrow3D[] = [];
  if (req.includeQuiver) {
    checkAbort(signal);
    for (let x = -9; x <= 11; x += 2.5) {
      for (let y = -2.0; y <= 3.0; y += 1.25) {
        for (let z = -6.0; z <= 6.0; z += 3.0) {
          const vel = FluidDynamics3D.getVelocity({ x, y, z }, fluidParams);
          quiverVectors.push({
            x,
            y,
            z,
            u: vel.u,
            v: vel.v,
            w: vel.w,
            speed: vel.speed,
          });
        }
      }
    }
  }

  const cal = req.calibration;
  const isBluffWake =
    cal &&
    ((cal.modelClass === 'bluff_body' && cal.wakeTurbulenceOnset >= 0.25) ||
      (cal.modelClass === 'car' && cal.wakeTurbulenceOnset >= 0.35));
  const isUnsteady = req.isStalled || req.modelType === 'cylinder' || Boolean(isBluffWake);

  const meta: FlowField3DMeta = {
    solverModel: FluidDynamics3D.SOLVER_MODEL,
    vInf,
    noseX: surfaceField ? surfaceField.minX : -6.7,
    halfSpan: surfaceField ? surfaceField.halfSpan : req.modelType === 'cylinder' ? 1.4 : 6.0,
    isUnsteady,
    emitterFrame,
    modelBounds,
    flowProfile,
    referenceSpanSection,
    streamlines,
    quiverVectors,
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
  };

  const packed = packFlowField3DBinary(meta, gridData);
  bakedFlowCache.set(flowCacheKey, packed);
  while (bakedFlowCache.size > MAX_BAKED_FLOW_CACHE) {
    const oldest = bakedFlowCache.keys().next().value;
    if (oldest === undefined) break;
    bakedFlowCache.delete(oldest);
  }
  return packed;
}

/**
 * Computes per-vertex surface CFD pressure RGB colors on the backend from packed
 * world-space normals & AoA/stall parameters, returning an `'AFHC'` Float32Array buffer.
 */
export function computeSurfaceHeatmapColors(
  meta: SurfaceHeatmapMeta,
  positions: Float32Array,
  normals: Float32Array
): ArrayBuffer {
  const count = Math.min(
    meta.vertexCount,
    Math.floor(positions.length / 3),
    Math.floor(normals.length / 3)
  );
  const colors = new Float32Array(count * 3);

  const aoaRad = (meta.aoaDeg * Math.PI) / 180;
  const wxRaw = Math.cos(aoaRad);
  const wyRaw = -Math.sin(aoaRad);
  const wzRaw = 0;
  const wLen = Math.hypot(wxRaw, wyRaw, wzRaw) || 1;
  const wx = wxRaw / wLen;
  const wy = wyRaw / wLen;
  const wz = wzRaw / wLen;

  const isStalled = meta.isStalled ?? (Math.abs(meta.aoaDeg) >= 16.5 && meta.cl < 1.3);

  for (let i = 0; i < count; i++) {
    const idx = i * 3;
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

    const dot = -(nx * wx + ny * wy + nz * wz);
    let r = 0;
    let g = 0.5;
    let b = 1.0;

    if (isStalled) {
      r = 0.95;
      g = 0.15 + Math.sin(i * 0.3) * 0.1;
      b = 0.25;
    } else if (dot > 0.05) {
      const t = Math.min(1.0, dot * 1.3);
      if (t < 0.5) {
        r = 0.1 + (t / 0.5) * 0.8;
        g = 0.7 + (t / 0.5) * 0.2;
        b = 0.1;
      } else {
        r = 0.9 + (t - 0.5) * 0.2;
        g = 0.9 - (t - 0.5) * 0.8;
        b = 0.05;
      }
    } else {
      const suction = Math.min(1.0, Math.abs(dot) * 1.5);
      r = 0.02;
      g = 0.5 + (1.0 - suction) * 0.4;
      b = 0.95;
    }

    colors[idx] = r;
    colors[idx + 1] = g;
    colors[idx + 2] = b;
  }

  return packHeatmapColorsBinary(colors);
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
