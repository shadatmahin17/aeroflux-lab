import type { SimulationContext, SimulationEngine, ValidationResult } from '../../contracts/SimulationMetadata';
import type { Fluid3DFlowInput } from '../../contracts/SimulationInput';
import type { Fluid3DFlowOutput } from '../../contracts/SimulationOutput';
import { fetchFlowField3D } from '../../../services/cfd3dClient';

export class Fluid3DFlowEngine implements SimulationEngine<Fluid3DFlowInput, Fluid3DFlowOutput> {
  public readonly id = 'fluid-3d';
  public readonly version = '3.0.0-server';

  public validate(input: Fluid3DFlowInput): ValidationResult {
    const issues: ValidationResult['issues'] = [];
    if (!Number.isFinite(input.aoaDeg) || !Number.isFinite(input.airspeedKts)) {
      issues.push({
        code: 'INVALID_FLOW_STATE',
        severity: 'error',
        message: 'Fluid3D requires finite AoA and airspeed.',
      });
    }
    if (input.mach > 0.7) {
      issues.push({
        code: 'VLM_COMPRESSIBILITY_WARNING',
        severity: 'warning',
        message: `Mach ${input.mach.toFixed(2)} > 0.70: 3D reduced-order VLM omits transonic shock-boundary interaction.`,
      });
    }
    return { valid: issues.every((i) => i.severity !== 'error'), issues };
  }

  public async run(input: Fluid3DFlowInput, context: SimulationContext): Promise<Fluid3DFlowOutput> {
    context.onProgress?.(0.25, 'Solving 3D Eulerian flow field & SDF on backend');
    const res = await fetchFlowField3D(
      {
        modelType: input.modelType,
        aoaDeg: input.aoaDeg,
        airspeed_kts: input.airspeedKts,
        mach: input.mach,
        altitude_ft: input.altitudeFt,
        flapsDeg: input.flapsDeg,
        viscosity: input.viscosity ?? 0.35,
        isStalled: input.isStalled,
        cl: input.cl,
        cd: input.cd,
        streamlineResolution: input.streamlineResolution ?? 1.0,
        rakeSpread: input.rakeSpread ?? 1.0,
        geometryHash: input.geometryHash ?? null,
        calibration: input.calibration ?? null,
        includeStreamlines: true,
        includeQuiver: false,
      },
      context.signal
    );

    const flat: number[] = [];
    const offsets: number[] = [];
    for (const s of res.meta.streamlines) {
      offsets.push(flat.length / 6);
      for (const p of s.points) {
        flat.push(p.x, p.y, p.z, p.speed, p.pressureCoeff, p.vorticity);
      }
    }
    offsets.push(flat.length / 6);

    const { gridHeader } = res.meta;
    context.onProgress?.(1.0, 'Complete');
    return {
      bounds: {
        minX: gridHeader.minX,
        maxX: gridHeader.maxX,
        minY: gridHeader.minY,
        maxY: gridHeader.maxY,
        minZ: gridHeader.minZ,
        maxZ: gridHeader.maxZ,
        dMin: 0.16,
        cellSize: (gridHeader.maxX - gridHeader.minX) / Math.max(1, gridHeader.nx - 1),
      },
      gridResolution: { nx: 84, ny: 48, nz: 84 },
      streamlines: new Float32Array(flat),
      streamlineOffsets: new Uint32Array(offsets),
    };
  }

  public cancel(): void {
    // Cancellation handled via AbortController signal
  }
}
