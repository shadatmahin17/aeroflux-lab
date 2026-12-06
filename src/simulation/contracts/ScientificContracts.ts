import { ISA_CONSTANTS } from '../../shared/aircraftCatalog';
import {
  AircraftModelConfig,
  AircraftModelType,
  CompressibilityRegime,
  RegimeWarning,
  ReynoldsRegime,
} from '../../types/aerodynamics';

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

export interface FlowConditions {
  altitude: number;
  velocity: number;
  chord: number;
  angleOfAttackDeg: number;
  flapsDeg: number;
  temperature: number;
  pressure: number;
  density: number;
  dynamicViscosity: number;
  speedOfSound: number;
  dynamicPressure: number;
  mach: number;
  reynolds: number;
  knudsen: number;
  reynoldsRegime: ReynoldsRegime;
  compressibilityRegime: CompressibilityRegime;
  prandtlGlauertFactor: number;
  continuumValid: boolean;
  regimeWarnings: RegimeWarning[];
}

export interface AircraftGeometry {
  modelType: AircraftModelType;
  name: string;
  referenceArea: number;
  referenceChord: number;
  wingspan: number;
  aspectRatio: number;
  oswaldEfficiency: number;
  sweepAngle: number;
  thicknessRatio: number;
  camberRatio: number;
  coordinateSystem: CoordinateSystemSpec;
}

export interface AeroResult {
  liftCoefficient: number;
  dragCoefficient: number;
  momentCoefficient: number;
  lift: number;
  drag: number;
  ldRatio: number;
  reynolds: number;
  mach: number;
  cd0: number;
  cdi: number;
  cdSep: number;
  cdWave: number;
  inducedAlphaDeg: number;
  downwashAngleDeg: number;
  equivalentCirculation: number;
  ellipticRootCirculation: number;
  kuttaTeDeltaCp: number;
  isStalled: boolean;
  stallMarginDeg: number;
  flowState: string;
}

function classifyReynoldsLocal(re: number): ReynoldsRegime {
  if (re < 1e5) return 'laminar-dominated';
  if (re < 5e5) return 'transitional-regime';
  return 'turbulent-dominated';
}

export function deriveFlowConditions(params: {
  altitude_m: number;
  velocity_ms: number;
  chord_m: number;
  angleOfAttackDeg?: number;
  flapsDeg?: number;
}): FlowConditions {
  const h = Math.max(0, Math.min(ISA_CONSTANTS.MAX_ALTITUDE_M, params.altitude_m));
  const V = Math.max(0, params.velocity_ms);
  const c = Math.max(1e-4, params.chord_m);

  let temperature: number;
  let pressure: number;
  if (h <= ISA_CONSTANTS.TROPOPAUSE_M) {
    temperature = ISA_CONSTANTS.T0_K - ISA_CONSTANTS.LAPSE_RATE_K_M * h;
    const exponent =
      ISA_CONSTANTS.G0_M_S2 / (ISA_CONSTANTS.R_SPECIFIC_J_KG_K * ISA_CONSTANTS.LAPSE_RATE_K_M);
    pressure = ISA_CONSTANTS.P0_PA * Math.pow(temperature / ISA_CONSTANTS.T0_K, exponent);
  } else {
    temperature = ISA_CONSTANTS.T0_K - ISA_CONSTANTS.LAPSE_RATE_K_M * ISA_CONSTANTS.TROPOPAUSE_M;
    const p11 =
      ISA_CONSTANTS.P0_PA *
      Math.pow(
        temperature / ISA_CONSTANTS.T0_K,
        ISA_CONSTANTS.G0_M_S2 / (ISA_CONSTANTS.R_SPECIFIC_J_KG_K * ISA_CONSTANTS.LAPSE_RATE_K_M)
      );
    pressure =
      p11 *
      Math.exp((-ISA_CONSTANTS.G0_M_S2 * (h - ISA_CONSTANTS.TROPOPAUSE_M)) / (ISA_CONSTANTS.R_SPECIFIC_J_KG_K * temperature));
  }

  const density = pressure / (ISA_CONSTANTS.R_SPECIFIC_J_KG_K * temperature);
  const dynamicViscosity =
    ISA_CONSTANTS.MU0_PA_S *
    Math.pow(temperature / ISA_CONSTANTS.T0_K, 1.5) *
    ((ISA_CONSTANTS.T0_K + ISA_CONSTANTS.SUTHERLAND_C_K) /
      (temperature + ISA_CONSTANTS.SUTHERLAND_C_K));
  const speedOfSound = Math.sqrt(
    ISA_CONSTANTS.GAMMA * ISA_CONSTANTS.R_SPECIFIC_J_KG_K * temperature
  );

  const dynamicPressure = 0.5 * density * V * V;
  const mach = speedOfSound > 0 ? V / speedOfSound : 0;
  const reynolds = dynamicViscosity > 0 ? (density * V * c) / dynamicViscosity : 0;
  const knudsen = reynolds > 1e-6 ? Math.sqrt((ISA_CONSTANTS.GAMMA * Math.PI) / 2) * (mach / reynolds) : 0;
  const continuumValid = knudsen <= 0.01;
  const beta = mach < 0.99 ? Math.sqrt(Math.max(0.01, 1 - mach * mach)) : 0.1;

  let compressibilityRegime: CompressibilityRegime = 'incompressible';
  if (mach > 0.7) compressibilityRegime = 'transonic-limit';
  else if (mach > 0.3) compressibilityRegime = 'prandtl-glauert';

  const regimeWarnings: RegimeWarning[] = [];
  if (!continuumValid) {
    regimeWarnings.push({
      code: 'KNUDSEN_NON_CONTINUUM',
      severity: 'critical',
      title: 'Knudsen Continuum Limit Exceeded',
      detail: `Kn = ${knudsen.toExponential(2)} exceeds 0.01 continuum threshold.`,
    });
  }

  return {
    altitude: h,
    velocity: V,
    chord: c,
    angleOfAttackDeg: params.angleOfAttackDeg ?? 0,
    flapsDeg: params.flapsDeg ?? 0,
    temperature,
    pressure,
    density,
    dynamicViscosity,
    speedOfSound,
    dynamicPressure,
    mach,
    reynolds,
    knudsen,
    reynoldsRegime: classifyReynoldsLocal(reynolds),
    compressibilityRegime,
    prandtlGlauertFactor: beta,
    continuumValid,
    regimeWarnings,
  };
}

export function buildAircraftGeometryContract(cfg: AircraftModelConfig): AircraftGeometry {
  const referenceArea = cfg.wingspan * cfg.chord;
  const aspectRatio = (cfg.wingspan * cfg.wingspan) / Math.max(1e-6, referenceArea);
  return {
    modelType: cfg.id,
    name: cfg.name,
    referenceArea,
    referenceChord: cfg.chord,
    wingspan: cfg.wingspan,
    aspectRatio,
    oswaldEfficiency: cfg.oswaldEfficiency ?? 0.85,
    sweepAngle: cfg.sweepDeg ?? 0,
    thicknessRatio: cfg.thicknessRatio ?? 0.12,
    camberRatio: cfg.camberRatio ?? 0,
    coordinateSystem: CANONICAL_COORDINATE_SYSTEM,
  };
}

export function buildAeroResultFromForces(params: {
  geometry: AircraftGeometry;
  flow: FlowConditions;
  cl: number;
  cd0: number;
  cdSep: number;
  cdWave: number;
  cm?: number;
  kuttaTeDeltaCp?: number;
  isStalled: boolean;
  stallMarginDeg: number;
  flowState: string;
}): AeroResult {
  const ar = Math.max(0.2, params.geometry.aspectRatio);
  const e = Math.max(0.2, Math.min(1.0, params.geometry.oswaldEfficiency));
  const cdi = (params.cl * params.cl) / (Math.PI * ar * e);
  const cd = Math.max(0, params.cd0 + cdi + params.cdSep + params.cdWave);
  const drag = params.flow.dynamicPressure * params.geometry.referenceArea * cd;
  const lift = params.flow.dynamicPressure * params.geometry.referenceArea * params.cl;
  const ldRatio = drag > 1e-6 ? lift / drag : 0;
  const inducedAlphaRad = params.cl / (Math.PI * ar * e);
  const inducedAlphaDeg = (inducedAlphaRad * 180) / Math.PI;
  const downwashAngleDeg = inducedAlphaDeg * 2;
  const equivalentCirculation = 0.5 * params.flow.velocity * params.geometry.referenceChord * params.cl;
  const ellipticRootCirculation = (2 * params.flow.velocity * params.geometry.referenceArea * params.cl) / (Math.PI * Math.max(0.1, params.geometry.wingspan));

  return {
    liftCoefficient: params.cl,
    dragCoefficient: cd,
    momentCoefficient: params.cm ?? -0.25 * params.cl * 0.1,
    lift,
    drag,
    ldRatio,
    reynolds: params.flow.reynolds,
    mach: params.flow.mach,
    cd0: params.cd0,
    cdi,
    cdSep: params.cdSep,
    cdWave: params.cdWave,
    inducedAlphaDeg,
    downwashAngleDeg,
    equivalentCirculation,
    ellipticRootCirculation,
    kuttaTeDeltaCp: params.kuttaTeDeltaCp ?? 0,
    isStalled: params.isStalled,
    stallMarginDeg: params.stallMarginDeg,
    flowState: params.flowState,
  };
}
