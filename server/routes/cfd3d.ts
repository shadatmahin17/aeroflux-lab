import { gzip } from 'node:zlib';
import { promisify } from 'node:util';
import express, { type NextFunction, type Request, type Response, type Router } from 'express';
import {
  SOLVER_LABEL_3D,
  VALID_MODEL_TYPES,
  type CustomAirfoilOverride,
  type CustomGlbOverride,
} from '../../src/shared/aircraftCatalog.ts';
import {
  type Envelope3DRequest,
  type FlowField3DRequest,
  type LearningEvalRequest,
  type MeshReanalyzeRequest,
  type ProceduralMeshRequest,
  type Report3DRequest,
  type Solve3DRequest,
  unpackHeatmapRequestBinary,
} from '../../src/shared/cfdContracts.ts';
import type { AircraftModelType, SimulationParams } from '../../src/types/aerodynamics.ts';
import { AXIS_DIRS, sanitizeCalibration, type AxisDir, type BoundingBoxDims } from '../../src/lib/calibration.ts';
import {
  bakeFlowField3D,
  buildProceduralMeshDto,
  computeSurfaceHeatmapColors,
  SurfaceHeatmapGeometryMissError,
} from '../cfd3d/flowFieldBaker.ts';

const gzipAsync = promisify(gzip);

function clientAcceptsGzip(req: Request): boolean {
  const accept = req.headers['accept-encoding'];
  if (typeof accept !== 'string') return false;
  return /\bgzip\b/i.test(accept);
}

async function sendBinaryResponse(
  req: Request,
  res: Response,
  raw: ArrayBuffer,
  signal?: AbortSignal
): Promise<void> {
  const rawBuf = Buffer.from(raw);
  res.setHeader('Content-Type', 'application/octet-stream');
  res.setHeader('Cache-Control', 'no-store');
  if (rawBuf.byteLength > 2048 && clientAcceptsGzip(req)) {
    const compressed = await gzipAsync(rawBuf, { level: 1 });
    if (signal?.aborted || res.writableEnded) return;
    res.setHeader('Content-Encoding', 'gzip');
    res.setHeader('Vary', 'Accept-Encoding');
    res.send(compressed);
    return;
  }
  if (signal?.aborted || res.writableEnded) return;
  res.send(rawBuf);
}

async function sendJsonMaybeGzip(req: Request, res: Response, data: unknown): Promise<void> {
  if (clientAcceptsGzip(req)) {
    const jsonStr = JSON.stringify(data);
    if (jsonStr.length > 4096) {
      const compressed = await gzipAsync(Buffer.from(jsonStr, 'utf8'), { level: 4 });
      if (res.writableEnded) return;
      res.setHeader('Content-Type', 'application/json; charset=utf-8');
      res.setHeader('Content-Encoding', 'gzip');
      res.setHeader('Vary', 'Accept-Encoding');
      res.send(compressed);
      return;
    }
  }
  res.json(data);
}
import {
  analyzeGlbBuffer,
  reanalyzeCachedGeometry,
} from '../geometry/meshAnalyzer.ts';
import {
  computeBenchmarkMatchConditions,
  computeFlightEnvelopeMatrix,
  evaluateLearningModule,
  solve3DFull,
} from '../physics/aircraftPhysics.ts';
import { generateEngineeringReportServer } from '../reporting/engineeringReport.ts';
import { sanitizeDownloadFilename } from '../lib/security.ts';

class HttpValidationError extends Error {
  status: number;
  constructor(message: string, status = 400) {
    super(message);
    this.name = 'HttpValidationError';
    this.status = status;
  }
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function assertFiniteNumber(val: unknown, name: string, min = -Infinity, max = Infinity): number {
  if (typeof val !== 'number' || !Number.isFinite(val)) {
    throw new HttpValidationError(`Invalid or missing finite number for "${name}".`, 400);
  }
  if (val < min || val > max) {
    throw new HttpValidationError(`Parameter "${name}" (${val}) out of allowed range [${min}, ${max}].`, 400);
  }
  return val;
}

function optionalFiniteNumber(
  val: unknown,
  name: string,
  min = -Infinity,
  max = Infinity
): number | undefined {
  if (val === undefined || val === null) return undefined;
  return assertFiniteNumber(val, name, min, max);
}

function assertModelType(val: unknown): AircraftModelType {
  if (typeof val !== 'string' || !VALID_MODEL_TYPES.includes(val as AircraftModelType)) {
    throw new HttpValidationError(`Invalid modelType "${String(val)}".`, 400);
  }
  return val as AircraftModelType;
}

function validateAxisDir(val: unknown, name: string): AxisDir | undefined {
  if (val === undefined || val === null) return undefined;
  if (typeof val !== 'string' || !(AXIS_DIRS as readonly string[]).includes(val)) {
    throw new HttpValidationError(`Invalid axis direction "${String(val)}" for "${name}".`, 400);
  }
  return val as AxisDir;
}

function validateCustomCoords(coords: unknown): [number, number][] | null | undefined {
  if (coords === undefined || coords === null) return coords;
  if (!Array.isArray(coords) || coords.length > 2048) {
    throw new HttpValidationError('customAirfoilCoords must be an array with at most 2048 points.', 400);
  }
  const out: [number, number][] = [];
  for (let i = 0; i < coords.length; i++) {
    const pt = coords[i];
    if (
      !Array.isArray(pt) ||
      pt.length < 2 ||
      typeof pt[0] !== 'number' ||
      !Number.isFinite(pt[0]) ||
      typeof pt[1] !== 'number' ||
      !Number.isFinite(pt[1])
    ) {
      throw new HttpValidationError(`Invalid coordinate point at index ${i}.`, 400);
    }
    out.push([pt[0], pt[1]]);
  }
  return out;
}

function validateCustomAirfoil(raw: unknown): CustomAirfoilOverride | null | undefined {
  if (raw === undefined || raw === null) return raw;
  if (!isPlainObject(raw)) {
    throw new HttpValidationError('customAirfoil must be an object or null.', 400);
  }
  const coords = validateCustomCoords(raw.coords);
  return {
    name: typeof raw.name === 'string' && raw.name.trim() ? raw.name.trim().slice(0, 120) : 'Custom Airfoil',
    coords: coords ?? undefined,
    cl0: optionalFiniteNumber(raw.cl0, 'customAirfoil.cl0', -3, 3) ?? 0,
    alphaZeroLift: optionalFiniteNumber(raw.alphaZeroLift, 'customAirfoil.alphaZeroLift', -30, 30) ?? 0,
    clMax: optionalFiniteNumber(raw.clMax, 'customAirfoil.clMax', 0.2, 4.5) ?? 1.5,
    cd0: optionalFiniteNumber(raw.cd0, 'customAirfoil.cd0', 0.001, 2.0) ?? 0.008,
    stallAngle: optionalFiniteNumber(raw.stallAngle, 'customAirfoil.stallAngle', 0, 45) ?? 15.5,
  };
}

function validateCustomGlb(raw: unknown): CustomGlbOverride | null | undefined {
  if (raw === undefined || raw === null) return raw;
  if (!isPlainObject(raw)) {
    throw new HttpValidationError('customGlb must be an object or null.', 400);
  }
  const rawName =
    typeof raw.fileName === 'string' && raw.fileName.trim()
      ? raw.fileName.trim()
      : typeof raw.name === 'string' && raw.name.trim()
        ? raw.name.trim()
        : 'custom_model.glb';

  let bounds: BoundingBoxDims | null = null;
  if (isPlainObject(raw.bounds)) {
    const bx = optionalFiniteNumber(raw.bounds.x, 'customGlb.bounds.x', 0.001, 10000);
    const by = optionalFiniteNumber(raw.bounds.y, 'customGlb.bounds.y', 0.001, 10000);
    const bz = optionalFiniteNumber(raw.bounds.z, 'customGlb.bounds.z', 0.001, 10000);
    if (bx !== undefined && by !== undefined && bz !== undefined) {
      bounds = { x: bx, y: by, z: bz };
    }
  }

  return {
    fileName: rawName.slice(0, 140),
    calibration: sanitizeCalibration(isPlainObject(raw.calibration) ? raw.calibration : null),
    bounds,
  };
}

function setupAbortAndTimeout(req: Request, res: Response, timeoutMs = 25_000) {
  const ac = new AbortController();
  let timedOut = false;

  const timer = setTimeout(() => {
    timedOut = true;
    ac.abort();
  }, timeoutMs);

  const onResClose = () => {
    if (!res.writableFinished) {
      ac.abort();
    }
  };
  const onReqAborted = () => {
    ac.abort();
  };
  req.on('aborted', onReqAborted);
  res.on('close', onResClose);

  return {
    signal: ac.signal,
    wasTimedOut: () => timedOut,
    cleanup: () => {
      clearTimeout(timer);
      req.off('aborted', onReqAborted);
      res.off('close', onResClose);
    },
  };
}

export function createCfd3dRouter(): Router {
  const router = express.Router();

  router.get('/health', (_req: Request, res: Response) => {
    res.json({
      ok: true,
      engine: SOLVER_LABEL_3D,
      timestamp: new Date().toISOString(),
    });
  });

  router.post('/solve', async (req: Request, res: Response, next: NextFunction) => {
    try {
      if (!isPlainObject(req.body)) {
        throw new HttpValidationError('Request body must be a JSON object.', 400);
      }
      const payload: Solve3DRequest = {
        modelType: assertModelType(req.body.modelType),
        angle_of_attack: assertFiniteNumber(req.body.angle_of_attack, 'angle_of_attack', -45, 45),
        airspeed_kts: assertFiniteNumber(req.body.airspeed_kts, 'airspeed_kts', 1, 2500),
        altitude_ft: assertFiniteNumber(req.body.altitude_ft, 'altitude_ft', -1000, 100000),
        flaps_deg: optionalFiniteNumber(req.body.flaps_deg, 'flaps_deg', 0, 50) ?? 0,
        customAirfoil: validateCustomAirfoil(req.body.customAirfoil),
        customGlb: validateCustomGlb(req.body.customGlb),
        includeSweeps: req.body.includeSweeps === undefined ? true : Boolean(req.body.includeSweeps),
      };
      const result = solve3DFull(payload);
      await sendJsonMaybeGzip(req, res, result);
    } catch (err) {
      next(err);
    }
  });

  router.post('/envelope', async (req: Request, res: Response, next: NextFunction) => {
    try {
      if (!isPlainObject(req.body)) {
        throw new HttpValidationError('Request body must be a JSON object.', 400);
      }
      const payload: Envelope3DRequest = {
        modelType: assertModelType(req.body.modelType),
        angle_of_attack: assertFiniteNumber(req.body.angle_of_attack, 'angle_of_attack', -45, 45),
        airspeed_kts: assertFiniteNumber(req.body.airspeed_kts, 'airspeed_kts', 1, 2500),
        altitude_ft: assertFiniteNumber(req.body.altitude_ft, 'altitude_ft', -1000, 100000),
        flaps_deg: optionalFiniteNumber(req.body.flaps_deg, 'flaps_deg', 0, 50) ?? 0,
        customAirfoil: validateCustomAirfoil(req.body.customAirfoil),
        customGlb: validateCustomGlb(req.body.customGlb),
      };
      await sendJsonMaybeGzip(req, res, computeFlightEnvelopeMatrix(payload));
    } catch (err) {
      next(err);
    }
  });

  router.post('/benchmark-match', (req: Request, res: Response, next: NextFunction) => {
    try {
      if (!isPlainObject(req.body)) {
        throw new HttpValidationError('Request body must be a JSON object.', 400);
      }
      const modelType = req.body.modelType;
      if (modelType !== 'naca0012' && modelType !== 'naca2412' && modelType !== 'validation_wing') {
        throw new HttpValidationError(
          'modelType must be one of "naca0012", "naca2412", or "validation_wing".',
          400
        );
      }
      const targetRe = optionalFiniteNumber(req.body.targetRe, 'targetRe', 1e4, 1e9) ?? 3_000_000;
      const targetMach = optionalFiniteNumber(req.body.targetMach, 'targetMach', 0.01, 2.5) ?? 0.15;
      res.json(computeBenchmarkMatchConditions(modelType, targetRe, targetMach));
    } catch (err) {
      next(err);
    }
  });

  router.post('/learning-eval', (req: Request, res: Response, next: NextFunction) => {
    try {
      if (!isPlainObject(req.body)) {
        throw new HttpValidationError('Request body must be a JSON object.', 400);
      }
      const mod = req.body.module;
      if (
        mod !== 'atmosphere' &&
        mod !== 'cp-stall' &&
        mod !== 'lifting-line' &&
        mod !== 'boundary-layer' &&
        mod !== 'benchmark-match'
      ) {
        throw new HttpValidationError(
          'module must be one of "atmosphere", "cp-stall", "lifting-line", "boundary-layer", or "benchmark-match".',
          400
        );
      }
      const foilId =
        req.body.foilId === 'naca0012' || req.body.foilId === 'naca2412'
          ? req.body.foilId
          : undefined;
      const payload: LearningEvalRequest = {
        module: mod,
        modelType: req.body.modelType !== undefined ? assertModelType(req.body.modelType) : undefined,
        foilId,
        altitude_m: optionalFiniteNumber(req.body.altitude_m, 'altitude_m', 0, 20000),
        altitude_ft: optionalFiniteNumber(req.body.altitude_ft, 'altitude_ft', -1000, 100000),
        velocity_ms: optionalFiniteNumber(req.body.velocity_ms, 'velocity_ms', 0.1, 1500),
        airspeed_kts: optionalFiniteNumber(req.body.airspeed_kts, 'airspeed_kts', 1, 2500),
        chord_m: optionalFiniteNumber(req.body.chord_m, 'chord_m', 0.05, 50),
        aoa_deg: optionalFiniteNumber(req.body.aoa_deg, 'aoa_deg', -45, 45),
        mach: optionalFiniteNumber(req.body.mach, 'mach', 0, 10),
        reynolds: optionalFiniteNumber(req.body.reynolds, 'reynolds', 1e3, 1e10),
        xc: optionalFiniteNumber(req.body.xc, 'xc', 0.01, 1.0),
        cd0: optionalFiniteNumber(req.body.cd0, 'cd0', 0.001, 0.5),
        wingspan_m: optionalFiniteNumber(req.body.wingspan_m, 'wingspan_m', 0.1, 200),
        wingArea_m2: optionalFiniteNumber(req.body.wingArea_m2, 'wingArea_m2', 0.05, 5000),
        aspectRatio: optionalFiniteNumber(req.body.aspectRatio, 'aspectRatio', 0.5, 50),
        sweepDeg: optionalFiniteNumber(req.body.sweepDeg, 'sweepDeg', -45, 75),
        oswaldEfficiency: optionalFiniteNumber(req.body.oswaldEfficiency, 'oswaldEfficiency', 0.1, 1.0),
        targetRe: optionalFiniteNumber(req.body.targetRe, 'targetRe', 1e4, 1e9),
        targetMach: optionalFiniteNumber(req.body.targetMach, 'targetMach', 0.01, 2.5),
        customAirfoil: validateCustomAirfoil(req.body.customAirfoil),
        customGlb: validateCustomGlb(req.body.customGlb),
      };
      res.json(evaluateLearningModule(payload));
    } catch (err) {
      next(err);
    }
  });

  router.post(
    '/mesh-analyze',
    express.raw({ type: 'application/octet-stream', limit: '50mb' }),
    async (req: Request, res: Response, next: NextFunction) => {
      try {
        const body = req.body;
        if (!Buffer.isBuffer(body) || body.byteLength < 12) {
          throw new HttpValidationError('Expected binary .glb payload in request body.', 400);
        }
        const magic = body.readUInt32LE(0);
        if (magic !== 0x46546c67) {
          throw new HttpValidationError('Invalid GLB binary magic header (expected glTF).', 400);
        }
        const rawNameHeader =
          req.header('x-filename') ??
          (typeof req.query.filename === 'string' ? req.query.filename : 'custom_model.glb');
        const safeName = sanitizeDownloadFilename(rawNameHeader, 'custom_model.glb');
        const result = await analyzeGlbBuffer(body, safeName);
        res.json(result);
      } catch (err) {
        if (err instanceof HttpValidationError) {
          next(err);
          return;
        }
        next(new HttpValidationError(err instanceof Error ? err.message : 'Failed to parse GLB mesh.', 400));
      }
    }
  );

  router.post('/mesh-reanalyze', (req: Request, res: Response, next: NextFunction) => {
    try {
      if (!isPlainObject(req.body) || typeof req.body.geometryHash !== 'string' || !req.body.geometryHash.trim()) {
        throw new HttpValidationError('Missing required "geometryHash" string.', 400);
      }
      const payload: MeshReanalyzeRequest = {
        geometryHash: req.body.geometryHash.trim(),
        fileName: typeof req.body.fileName === 'string' ? req.body.fileName.slice(0, 140) : undefined,
        noseAxis: validateAxisDir(req.body.noseAxis, 'noseAxis'),
        upAxis: validateAxisDir(req.body.upAxis, 'upAxis'),
        flipNose: req.body.flipNose === undefined ? undefined : Boolean(req.body.flipNose),
        yawDeg: optionalFiniteNumber(req.body.yawDeg, 'yawDeg', -360, 360),
      };
      const updated = reanalyzeCachedGeometry(payload);
      if (!updated) {
        res.status(404).json({
          error: 'Geometry hash not found in server mesh cache; please re-upload the GLB asset.',
        });
        return;
      }
      res.json(updated);
    } catch (err) {
      next(err);
    }
  });

  router.post('/procedural-mesh', async (req: Request, res: Response, next: NextFunction) => {
    try {
      if (!isPlainObject(req.body)) {
        throw new HttpValidationError('Request body must be a JSON object.', 400);
      }
      const payload: ProceduralMeshRequest = {
        modelType: assertModelType(req.body.modelType),
        flapsDeg: optionalFiniteNumber(req.body.flapsDeg, 'flapsDeg', 0, 50),
        aoaDeg: optionalFiniteNumber(req.body.aoaDeg, 'aoaDeg', -45, 45),
        airspeedKts: optionalFiniteNumber(req.body.airspeedKts, 'airspeedKts', 1, 2500),
        liftForceN: optionalFiniteNumber(req.body.liftForceN, 'liftForceN', -1e8, 1e8),
        normalizeToTunnel:
          req.body.normalizeToTunnel === undefined ? true : Boolean(req.body.normalizeToTunnel),
        customAirfoilCoords: validateCustomCoords(req.body.customAirfoilCoords),
      };
      await sendJsonMaybeGzip(req, res, buildProceduralMeshDto(payload));
    } catch (err) {
      next(err);
    }
  });

  router.post(
    '/surface-heatmap',
    express.raw({ type: 'application/octet-stream', limit: '32mb' }),
    async (req: Request, res: Response, next: NextFunction) => {
      try {
        const body = req.body;
        if (!Buffer.isBuffer(body) || body.byteLength < 16) {
          throw new HttpValidationError('Expected binary AFHM surface-heatmap buffer.', 400);
        }
        const ab = new Uint8Array(body).buffer;
        const { meta, positions, normals } = unpackHeatmapRequestBinary(ab);
        assertModelType(meta.modelType);
        assertFiniteNumber(meta.aoaDeg, 'aoaDeg', -45, 45);
        assertFiniteNumber(meta.cl, 'cl', -20, 20);
        assertFiniteNumber(meta.vertexCount, 'vertexCount', 1, 2_000_000);

        const outBuf = computeSurfaceHeatmapColors(meta, positions, normals);
        await sendBinaryResponse(req, res, outBuf);
      } catch (err) {
        if (err instanceof SurfaceHeatmapGeometryMissError) {
          res.status(412).json({
            error: err.message,
            code: 'HEATMAP_GEOMETRY_MISSING',
          });
          return;
        }
        if (err instanceof HttpValidationError) {
          next(err);
          return;
        }
        next(new HttpValidationError(err instanceof Error ? err.message : 'Invalid AFHM payload.', 400));
      }
    }
  );

  router.post('/flow-field', async (req: Request, res: Response, next: NextFunction) => {
    const tracker = setupAbortAndTimeout(req, res, 25_000);
    try {
      if (!isPlainObject(req.body)) {
        throw new HttpValidationError('Request body must be a JSON object.', 400);
      }
      const payload: FlowField3DRequest = {
        modelType: assertModelType(req.body.modelType),
        aoaDeg: assertFiniteNumber(req.body.aoaDeg, 'aoaDeg', -45, 45),
        airspeed_kts: assertFiniteNumber(req.body.airspeed_kts, 'airspeed_kts', 1, 2500),
        mach: assertFiniteNumber(req.body.mach, 'mach', 0, 10),
        altitude_ft: assertFiniteNumber(req.body.altitude_ft, 'altitude_ft', -1000, 100000),
        flapsDeg: optionalFiniteNumber(req.body.flapsDeg, 'flapsDeg', 0, 50) ?? 0,
        viscosity: optionalFiniteNumber(req.body.viscosity, 'viscosity', 1e-8, 1.0) ?? 0.35,
        isStalled: Boolean(req.body.isStalled),
        cl: assertFiniteNumber(req.body.cl, 'cl', -20, 20),
        cd: assertFiniteNumber(req.body.cd, 'cd', 0, 20),
        timeSec: optionalFiniteNumber(req.body.timeSec, 'timeSec', 0, 1e7),
        rakeSpread: optionalFiniteNumber(req.body.rakeSpread, 'rakeSpread', 0.2, 3.0),
        layerGap: optionalFiniteNumber(req.body.layerGap, 'layerGap', 0.1, 4.0),
        streamlineResolution: optionalFiniteNumber(req.body.streamlineResolution, 'streamlineResolution', 0.3, 3.0),
        streamlineCount: optionalFiniteNumber(req.body.streamlineCount, 'streamlineCount', 2, 64),
        smokeDensity: optionalFiniteNumber(req.body.smokeDensity, 'smokeDensity', 0.1, 3.0),
        includeStreamlines:
          req.body.includeStreamlines === undefined ? true : Boolean(req.body.includeStreamlines),
        includeQuiver: req.body.includeQuiver === undefined ? false : Boolean(req.body.includeQuiver),
        unifiedRake: req.body.unifiedRake === undefined ? true : Boolean(req.body.unifiedRake),
        geometryHash: typeof req.body.geometryHash === 'string' ? req.body.geometryHash.trim() : null,
        flipNose: req.body.flipNose === undefined ? false : Boolean(req.body.flipNose),
        yawDeg: optionalFiniteNumber(req.body.yawDeg, 'yawDeg', -360, 360),
        customAirfoilCoords: validateCustomCoords(req.body.customAirfoilCoords),
        calibration: isPlainObject(req.body.calibration)
          ? sanitizeCalibration(req.body.calibration)
          : null,
      };

      const ab = await bakeFlowField3D(payload, tracker.signal);
      if (tracker.signal.aborted || res.writableEnded) {
        return;
      }
      await sendBinaryResponse(req, res, ab, tracker.signal);
    } catch (err) {
      if ((err as Error)?.name === 'AbortError' || tracker.signal.aborted) {
        if (!res.headersSent) {
          if (tracker.wasTimedOut()) {
            res.status(408).json({ error: '3D CFD flow-field computation timed out.' });
          } else {
            res.status(499).json({ error: '3D CFD flow-field request was aborted by client.' });
          }
        }
        return;
      }
      next(err);
    } finally {
      tracker.cleanup();
    }
  });

  router.post('/report', (req: Request, res: Response, next: NextFunction) => {
    try {
      if (!isPlainObject(req.body)) {
        throw new HttpValidationError('Request body must be a JSON object.', 400);
      }
      const format = req.body.format;
      if (
        format !== 'pdf' &&
        format !== 'markdown' &&
        format !== 'json' &&
        format !== 'telemetry-json' &&
        format !== 'telemetry-csv'
      ) {
        throw new HttpValidationError(`Invalid report format "${String(format)}".`, 400);
      }
      const modelType = assertModelType(req.body.modelType);
      if (!isPlainObject(req.body.params)) {
        throw new HttpValidationError('Missing simulation "params" object.', 400);
      }
      const p = req.body.params;
      const params: SimulationParams = {
        modelType,
        angle_of_attack: assertFiniteNumber(p.angle_of_attack, 'params.angle_of_attack', -45, 45),
        airspeed_kts: assertFiniteNumber(p.airspeed_kts, 'params.airspeed_kts', 1, 2500),
        altitude_ft: assertFiniteNumber(p.altitude_ft, 'params.altitude_ft', -1000, 100000),
        flaps_deg: optionalFiniteNumber(p.flaps_deg, 'params.flaps_deg', 0, 50) ?? 0,
        viscosity: optionalFiniteNumber(p.viscosity, 'params.viscosity', 0, 2) ?? 0.35,
        smoke_density: optionalFiniteNumber(p.smoke_density, 'params.smoke_density', 0, 5) ?? 0.8,
        show_streamlines: Boolean(p.show_streamlines ?? true),
        show_particles: Boolean(p.show_particles ?? true),
        show_heatmap: Boolean(p.show_heatmap ?? false),
        show_pressure_vectors: Boolean(p.show_pressure_vectors ?? true),
        show_quiver: Boolean(p.show_quiver ?? false),
        show_shockwaves: Boolean(p.show_shockwaves ?? true),
        audio_enabled: Boolean(p.audio_enabled ?? false),
        renderEngine: p.renderEngine === 'canvas' ? 'canvas' : 'webgl',
        renderShading:
          p.renderShading === 'wireframe' || p.renderShading === 'cfdHeatmap' || p.renderShading === 'xray'
            ? p.renderShading
            : 'pbr',
        customAirfoilVersion: optionalFiniteNumber(p.customAirfoilVersion, 'params.customAirfoilVersion', 0, 1e6),
        customGlbVersion: optionalFiniteNumber(p.customGlbVersion, 'params.customGlbVersion', 0, 1e6),
        customGlbFlipNose: Boolean(p.customGlbFlipNose ?? false),
        customGlbYawDeg: optionalFiniteNumber(p.customGlbYawDeg, 'params.customGlbYawDeg', -360, 360),
        show_stagnation_annotation: Boolean(p.show_stagnation_annotation ?? false),
        show_transition_annotation: Boolean(p.show_transition_annotation ?? false),
        show_separation_annotation: Boolean(p.show_separation_annotation ?? false),
        show_vortex_filaments: Boolean(p.show_vortex_filaments ?? false),
        show_downwash_vectors: Boolean(p.show_downwash_vectors ?? false),
        rake_spread: optionalFiniteNumber(p.rake_spread, 'params.rake_spread', 0.2, 3.0) ?? 1.0,
        layer_gap: optionalFiniteNumber(p.layer_gap, 'params.layer_gap', 0.1, 4.0) ?? 0.55,
        streamline_resolution:
          optionalFiniteNumber(p.streamline_resolution, 'params.streamline_resolution', 0.2, 3.0) ?? 1.0,
        streamline_count: optionalFiniteNumber(p.streamline_count, 'params.streamline_count', 1, 64) ?? 18,
        particle_count: optionalFiniteNumber(p.particle_count, 'params.particle_count', 0, 50000) ?? 480,
        flowDomainVersion: optionalFiniteNumber(p.flowDomainVersion, 'params.flowDomainVersion', 0, 1e6),
      };

      const payload: Report3DRequest = {
        format,
        modelType,
        params,
        customAirfoil: validateCustomAirfoil(req.body.customAirfoil),
        customGlb: validateCustomGlb(req.body.customGlb),
      };

      const result = generateEngineeringReportServer(payload);
      res.setHeader('Content-Type', result.contentType);
      res.setHeader('Content-Disposition', `attachment; filename="${result.fileName}"`);
      res.setHeader('Cache-Control', 'no-store');
      res.send(result.body);
    } catch (err) {
      next(err);
    }
  });

  return router;
}

export { HttpValidationError };
