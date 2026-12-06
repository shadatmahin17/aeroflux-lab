import type { SimulationContext, SimulationEngine, ValidationResult } from '../../contracts/SimulationMetadata';
import type { SiPhysicsInput } from '../../contracts/SimulationInput';
import type { SiPhysicsOutput } from '../../contracts/SimulationOutput';
import { AIRCRAFT_MODELS, ISA_CONSTANTS } from '../../../shared/aircraftCatalog';
import { solve3DCfd } from '../../../services/cfd3dClient';
import {
  buildAeroResultFromForces,
  buildAircraftGeometryContract,
  deriveFlowConditions,
} from '../../contracts/ScientificContracts';

export class SiPhysicsEngine implements SimulationEngine<SiPhysicsInput, SiPhysicsOutput> {
  public readonly id = 'si-physics';
  public readonly version = '3.0.0-server';

  public validate(input: SiPhysicsInput): ValidationResult {
    const issues: ValidationResult['issues'] = [];
    if (!AIRCRAFT_MODELS[input.modelType]) {
      issues.push({
        code: 'UNKNOWN_MODEL',
        severity: 'error',
        message: `Unknown aircraft model type "${input.modelType}".`,
      });
    }
    const altM = input.altitudeFt * ISA_CONSTANTS.FT_TO_M;
    if (!Number.isFinite(altM) || altM < 0 || altM > ISA_CONSTANTS.MAX_ALTITUDE_M) {
      issues.push({
        code: 'ISA_OUT_OF_RANGE',
        severity: 'error',
        message: `Altitude must be within 0..20,000 m (got ${altM.toFixed(1)} m).`,
      });
    }
    if (!Number.isFinite(input.airspeedKts) || input.airspeedKts < 0) {
      issues.push({
        code: 'INVALID_AIRSPEED',
        severity: 'error',
        message: 'Airspeed must be finite and >= 0 kts.',
      });
    }
    if (!Number.isFinite(input.angleOfAttackDeg)) {
      issues.push({
        code: 'INVALID_AOA',
        severity: 'error',
        message: 'Angle of attack must be finite.',
      });
    }
    return { valid: issues.every((i) => i.severity !== 'error'), issues };
  }

  public async run(input: SiPhysicsInput, context: SimulationContext): Promise<SiPhysicsOutput> {
    context.onProgress?.(0.2, 'Dispatching 3D SI physics solve to backend');
    const solved = await solve3DCfd(
      {
        modelType: input.modelType,
        angle_of_attack: input.angleOfAttackDeg,
        airspeed_kts: input.airspeedKts,
        altitude_ft: input.altitudeFt,
        flaps_deg: input.flapsDeg,
        includeSweeps: input.includePolarSweep !== false,
      },
      context.signal
    );

    const geometry = buildAircraftGeometryContract(solved.resolvedModel);
    const flow = deriveFlowConditions({
      altitude_m: input.altitudeFt * ISA_CONSTANTS.FT_TO_M,
      velocity_ms: input.airspeedKts * ISA_CONSTANTS.KTS_TO_MS,
      chord_m: solved.resolvedModel.chord,
      angleOfAttackDeg: input.angleOfAttackDeg,
      flapsDeg: input.flapsDeg,
    });
    const aeroResult = buildAeroResultFromForces({
      geometry,
      flow,
      cl: solved.telemetry.cl,
      cd0: solved.telemetry.cd0,
      cdSep: solved.telemetry.cdSep,
      cdWave: solved.telemetry.cdWave,
      kuttaTeDeltaCp: solved.telemetry.kuttaTeDeltaCp,
      isStalled: solved.telemetry.isStalled,
      stallMarginDeg: solved.telemetry.stallMargin,
      flowState: solved.telemetry.flowState,
    });

    context.onProgress?.(1.0, 'Complete');
    return {
      telemetry: solved.telemetry,
      flow,
      geometry,
      aeroResult,
      polarSweep: solved.alphaSweep.map((p) => ({
        aoaDeg: p.alphaDeg,
        cl: p.cl,
        cd: p.cd,
        ldRatio: p.ldRatio,
        cdi: p.cdi,
      })),
      benchmarkDeviation: solved.benchmark?.deviation ?? null,
    };
  }

  public cancel(): void {
    // Cancellation handled via AbortController signal
  }
}
