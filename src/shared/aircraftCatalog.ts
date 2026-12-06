import type {
  AircraftModelConfig,
  AircraftModelType,
} from '../types/aerodynamics.ts';
import type {
  AeroCalibration,
  BoundingBoxDims,
} from '../lib/calibration.ts';
import {
  DEFAULT_CALIBRATION,
  formatModelClassLabel,
} from '../lib/calibration.ts';

export const SOLVER_LABEL_3D =
  'Reduced-Order Biot–Savart Vortex-Lattice & Approximate SDF Surface-Constraint Model';
export const SOLVER_LABEL_2D =
  'Incompressible GPU D2Q9 Lattice-Boltzmann (LBM) Solver';

export const ISA_CONSTANTS = {
  T0_K: 288.15,
  P0_PA: 101325,
  LAPSE_RATE_K_M: 0.0065,
  R_SPECIFIC_J_KG_K: 287.058,
  GAMMA: 1.4,
  G0_M_S2: 9.80665,
  TROPOPAUSE_M: 11000,
  MAX_ALTITUDE_M: 20000,
  MU0_PA_S: 1.7894e-5,
  SUTHERLAND_C_K: 110.4,
  KTS_TO_MS: 0.514444,
  FT_TO_M: 0.3048,
} as const;

export interface PlanformPresetSpec {
  id: AircraftModelType;
  wingspan_m: number;
  wingArea_m2: number;
  sweepDeg: number;
  oswaldEfficiency: number;
  cd0: number;
  thicknessRatio: number;
  camberRatio: number;
  stallAngleDeg: number;
  cl0: number;
  alphaZeroLiftDeg: number;
  clMax: number;
  flapCapable: boolean;
  supersonicCapable: boolean;
}

export const PRESET_PLANFORMS: Record<AircraftModelType, PlanformPresetSpec> = {
  f22: {
    id: 'f22',
    wingspan_m: 13.56,
    wingArea_m2: 78.04,
    sweepDeg: 30,
    oswaldEfficiency: 0.76,
    cd0: 0.019,
    thicknessRatio: 0.055,
    camberRatio: 0.0,
    stallAngleDeg: 22,
    cl0: 0.0,
    alphaZeroLiftDeg: 0.0,
    clMax: 1.85,
    flapCapable: false,
    supersonicCapable: true,
  },
  airliner: {
    id: 'airliner',
    wingspan_m: 60.1,
    wingArea_m2: 377.0,
    sweepDeg: 32,
    oswaldEfficiency: 0.85,
    cd0: 0.024,
    thicknessRatio: 0.11,
    camberRatio: 0.024,
    stallAngleDeg: 15,
    cl0: 0.38,
    alphaZeroLiftDeg: -3.47,
    clMax: 2.25,
    flapCapable: true,
    supersonicCapable: false,
  },
  naca2412: {
    id: 'naca2412',
    wingspan_m: 11.0,
    wingArea_m2: 17.6,
    sweepDeg: 0,
    oswaldEfficiency: 0.82,
    cd0: 0.008,
    thicknessRatio: 0.12,
    camberRatio: 0.02,
    stallAngleDeg: 16,
    cl0: 0.25,
    alphaZeroLiftDeg: -2.1,
    clMax: 1.62,
    flapCapable: true,
    supersonicCapable: false,
  },
  naca0012: {
    id: 'naca0012',
    wingspan_m: 10.0,
    wingArea_m2: 15.0,
    sweepDeg: 0,
    oswaldEfficiency: 0.82,
    cd0: 0.007,
    thicknessRatio: 0.12,
    camberRatio: 0.0,
    stallAngleDeg: 15,
    cl0: 0.0,
    alphaZeroLiftDeg: 0.0,
    clMax: 1.45,
    flapCapable: true,
    supersonicCapable: false,
  },
  validation_wing: {
    id: 'validation_wing',
    wingspan_m: 9.0,
    wingArea_m2: 13.5,
    sweepDeg: 0,
    oswaldEfficiency: 0.95,
    cd0: 0.007,
    thicknessRatio: 0.12,
    camberRatio: 0.0,
    stallAngleDeg: 15,
    cl0: 0.0,
    alphaZeroLiftDeg: 0.0,
    clMax: 1.45,
    flapCapable: false,
    supersonicCapable: false,
  },
  custom_airfoil: {
    id: 'custom_airfoil',
    wingspan_m: 10.5,
    wingArea_m2: 16.275,
    sweepDeg: 0,
    oswaldEfficiency: 0.82,
    cd0: 0.008,
    thicknessRatio: 0.12,
    camberRatio: 0.015,
    stallAngleDeg: 15.5,
    cl0: 0.0,
    alphaZeroLiftDeg: 0.0,
    clMax: 1.5,
    flapCapable: true,
    supersonicCapable: false,
  },
  custom_glb: {
    id: 'custom_glb',
    wingspan_m: 14.0,
    wingArea_m2: 56.0,
    sweepDeg: 18,
    oswaldEfficiency: 0.80,
    cd0: 0.028,
    thicknessRatio: 0.10,
    camberRatio: 0.015,
    stallAngleDeg: 16,
    cl0: 0.15,
    alphaZeroLiftDeg: -1.8,
    clMax: 1.65,
    flapCapable: false,
    supersonicCapable: false,
  },
  concorde: {
    id: 'concorde',
    wingspan_m: 25.6,
    wingArea_m2: 358.25,
    sweepDeg: 55,
    oswaldEfficiency: 0.62,
    cd0: 0.015,
    thicknessRatio: 0.035,
    camberRatio: 0.008,
    stallAngleDeg: 19,
    cl0: 0.05,
    alphaZeroLiftDeg: -1.5,
    clMax: 1.40,
    flapCapable: false,
    supersonicCapable: true,
  },
  cylinder: {
    id: 'cylinder',
    wingspan_m: 5.0,
    wingArea_m2: 10.0,
    sweepDeg: 0,
    oswaldEfficiency: 0.70,
    cd0: 1.15,
    thicknessRatio: 0.44,
    camberRatio: 0.0,
    stallAngleDeg: 0,
    cl0: 0.0,
    alphaZeroLiftDeg: 0.0,
    clMax: 0.2,
    flapCapable: false,
    supersonicCapable: false,
  },
};

export const AIRCRAFT_MODELS: Record<AircraftModelType, AircraftModelConfig> = {
  f22: {
    id: 'f22',
    name: 'F-22 Raptor (Fighter)',
    category: 'Fighter',
    description:
      'Stealth air dominance fighter with chined forebody, razor-thin diamond wing section, and vortex lift at high AoA.',
    wingspan: PRESET_PLANFORMS.f22.wingspan_m,
    wingArea_m2: PRESET_PLANFORMS.f22.wingArea_m2,
    chord: PRESET_PLANFORMS.f22.wingArea_m2 / PRESET_PLANFORMS.f22.wingspan_m,
    sweepDeg: PRESET_PLANFORMS.f22.sweepDeg,
    oswaldEfficiency: PRESET_PLANFORMS.f22.oswaldEfficiency,
    thicknessRatio: PRESET_PLANFORMS.f22.thicknessRatio,
    camberRatio: PRESET_PLANFORMS.f22.camberRatio,
    stallAngle: PRESET_PLANFORMS.f22.stallAngleDeg,
    cl0: PRESET_PLANFORMS.f22.cl0,
    alphaZeroLift: PRESET_PLANFORMS.f22.alphaZeroLiftDeg,
    clMax: PRESET_PLANFORMS.f22.clMax,
    cd0: PRESET_PLANFORMS.f22.cd0,
    flapCapable: PRESET_PLANFORMS.f22.flapCapable,
    supersonicCapable: PRESET_PLANFORMS.f22.supersonicCapable,
    glbPath: '/models/f22_raptor.glb',
    hasGlbModel: true,
    referenceWeight_N: 294_000,
    nominalTestPoint: { aoaDeg: 5.0, airspeed_kts: 350, altitude_ft: 9843, flapsDeg: 0 },
  },
  airliner: {
    id: 'airliner',
    name: 'Boeing 787 (Transport)',
    category: 'Commercial',
    description:
      'Transonic widebody airliner with supercritical high-lift cambered wing section and underslung high-bypass turbofan.',
    wingspan: PRESET_PLANFORMS.airliner.wingspan_m,
    wingArea_m2: PRESET_PLANFORMS.airliner.wingArea_m2,
    chord: PRESET_PLANFORMS.airliner.wingArea_m2 / PRESET_PLANFORMS.airliner.wingspan_m,
    sweepDeg: PRESET_PLANFORMS.airliner.sweepDeg,
    oswaldEfficiency: PRESET_PLANFORMS.airliner.oswaldEfficiency,
    thicknessRatio: PRESET_PLANFORMS.airliner.thicknessRatio,
    camberRatio: PRESET_PLANFORMS.airliner.camberRatio,
    stallAngle: PRESET_PLANFORMS.airliner.stallAngleDeg,
    cl0: PRESET_PLANFORMS.airliner.cl0,
    alphaZeroLift: PRESET_PLANFORMS.airliner.alphaZeroLiftDeg,
    clMax: PRESET_PLANFORMS.airliner.clMax,
    cd0: PRESET_PLANFORMS.airliner.cd0,
    flapCapable: PRESET_PLANFORMS.airliner.flapCapable,
    supersonicCapable: PRESET_PLANFORMS.airliner.supersonicCapable,
    glbPath: '/models/boeing_787.glb',
    hasGlbModel: true,
    referenceWeight_N: 2_230_000,
    nominalTestPoint: { aoaDeg: 2.5, airspeed_kts: 490, altitude_ft: 35000, flapsDeg: 0 },
  },
  naca2412: {
    id: 'naca2412',
    name: 'Airfoil Section (NACA 2412)',
    category: 'Airfoil',
    description:
      'Classic cambered aviation airfoil (Cessna 172). 2% max camber at 40% chord with 12% thickness. Positive lift at 0° AoA.',
    wingspan: PRESET_PLANFORMS.naca2412.wingspan_m,
    wingArea_m2: PRESET_PLANFORMS.naca2412.wingArea_m2,
    chord: PRESET_PLANFORMS.naca2412.wingArea_m2 / PRESET_PLANFORMS.naca2412.wingspan_m,
    sweepDeg: PRESET_PLANFORMS.naca2412.sweepDeg,
    oswaldEfficiency: PRESET_PLANFORMS.naca2412.oswaldEfficiency,
    thicknessRatio: PRESET_PLANFORMS.naca2412.thicknessRatio,
    camberRatio: PRESET_PLANFORMS.naca2412.camberRatio,
    stallAngle: PRESET_PLANFORMS.naca2412.stallAngleDeg,
    cl0: PRESET_PLANFORMS.naca2412.cl0,
    alphaZeroLift: PRESET_PLANFORMS.naca2412.alphaZeroLiftDeg,
    clMax: PRESET_PLANFORMS.naca2412.clMax,
    cd0: PRESET_PLANFORMS.naca2412.cd0,
    flapCapable: PRESET_PLANFORMS.naca2412.flapCapable,
    supersonicCapable: PRESET_PLANFORMS.naca2412.supersonicCapable,
    glbPath: '/models/airfoil.glb',
    hasGlbModel: true,
    nominalTestPoint: { aoaDeg: 4.0, airspeed_kts: 150, altitude_ft: 0, flapsDeg: 0 },
  },
  naca0012: {
    id: 'naca0012',
    name: 'NACA 0012 (Symmetric)',
    category: 'Airfoil',
    description:
      'Zero camber symmetrical airfoil used on aerobatic aircraft and helicopter rotor blades. 0 lift at 0° AoA.',
    wingspan: PRESET_PLANFORMS.naca0012.wingspan_m,
    wingArea_m2: PRESET_PLANFORMS.naca0012.wingArea_m2,
    chord: PRESET_PLANFORMS.naca0012.wingArea_m2 / PRESET_PLANFORMS.naca0012.wingspan_m,
    sweepDeg: PRESET_PLANFORMS.naca0012.sweepDeg,
    oswaldEfficiency: PRESET_PLANFORMS.naca0012.oswaldEfficiency,
    thicknessRatio: PRESET_PLANFORMS.naca0012.thicknessRatio,
    camberRatio: PRESET_PLANFORMS.naca0012.camberRatio,
    stallAngle: PRESET_PLANFORMS.naca0012.stallAngleDeg,
    cl0: PRESET_PLANFORMS.naca0012.cl0,
    alphaZeroLift: PRESET_PLANFORMS.naca0012.alphaZeroLiftDeg,
    clMax: PRESET_PLANFORMS.naca0012.clMax,
    cd0: PRESET_PLANFORMS.naca0012.cd0,
    flapCapable: PRESET_PLANFORMS.naca0012.flapCapable,
    supersonicCapable: PRESET_PLANFORMS.naca0012.supersonicCapable,
    glbPath: '/models/airfoil.glb',
    hasGlbModel: true,
    nominalTestPoint: { aoaDeg: 0.0, airspeed_kts: 150, altitude_ft: 0, flapsDeg: 0 },
  },
  validation_wing: {
    id: 'validation_wing',
    name: 'Validation Wing: Rectangular AR 6 (NACA 0012)',
    category: 'Airfoil',
    description:
      'Unswept rectangular Prandtl lifting-line validation wing (b=9.0 m, c=1.5 m, AR=6.0 exact, e=0.95) at Re=3.0×10⁶, M=0.15.',
    wingspan: PRESET_PLANFORMS.validation_wing.wingspan_m,
    wingArea_m2: PRESET_PLANFORMS.validation_wing.wingArea_m2,
    chord:
      PRESET_PLANFORMS.validation_wing.wingArea_m2 /
      PRESET_PLANFORMS.validation_wing.wingspan_m,
    sweepDeg: PRESET_PLANFORMS.validation_wing.sweepDeg,
    oswaldEfficiency: PRESET_PLANFORMS.validation_wing.oswaldEfficiency,
    thicknessRatio: PRESET_PLANFORMS.validation_wing.thicknessRatio,
    camberRatio: PRESET_PLANFORMS.validation_wing.camberRatio,
    stallAngle: PRESET_PLANFORMS.validation_wing.stallAngleDeg,
    cl0: PRESET_PLANFORMS.validation_wing.cl0,
    alphaZeroLift: PRESET_PLANFORMS.validation_wing.alphaZeroLiftDeg,
    clMax: PRESET_PLANFORMS.validation_wing.clMax,
    cd0: PRESET_PLANFORMS.validation_wing.cd0,
    flapCapable: PRESET_PLANFORMS.validation_wing.flapCapable,
    supersonicCapable: PRESET_PLANFORMS.validation_wing.supersonicCapable,
    nominalTestPoint: { aoaDeg: 6.0, airspeed_kts: 99, altitude_ft: 2750, flapsDeg: 0 },
  },
  custom_airfoil: {
    id: 'custom_airfoil',
    name: '2D Lab Airfoil (Custom Wing)',
    category: 'Airfoil',
    description:
      'Extruded 3D finite wing built directly from your active 2D Airfoil Lab geometry, .dat upload, or Bézier shape edits.',
    wingspan: PRESET_PLANFORMS.custom_airfoil.wingspan_m,
    wingArea_m2: PRESET_PLANFORMS.custom_airfoil.wingArea_m2,
    chord:
      PRESET_PLANFORMS.custom_airfoil.wingArea_m2 /
      PRESET_PLANFORMS.custom_airfoil.wingspan_m,
    sweepDeg: PRESET_PLANFORMS.custom_airfoil.sweepDeg,
    oswaldEfficiency: PRESET_PLANFORMS.custom_airfoil.oswaldEfficiency,
    thicknessRatio: PRESET_PLANFORMS.custom_airfoil.thicknessRatio,
    camberRatio: PRESET_PLANFORMS.custom_airfoil.camberRatio,
    stallAngle: PRESET_PLANFORMS.custom_airfoil.stallAngleDeg,
    cl0: PRESET_PLANFORMS.custom_airfoil.cl0,
    alphaZeroLift: PRESET_PLANFORMS.custom_airfoil.alphaZeroLiftDeg,
    clMax: PRESET_PLANFORMS.custom_airfoil.clMax,
    cd0: PRESET_PLANFORMS.custom_airfoil.cd0,
    flapCapable: PRESET_PLANFORMS.custom_airfoil.flapCapable,
    supersonicCapable: PRESET_PLANFORMS.custom_airfoil.supersonicCapable,
    nominalTestPoint: { aoaDeg: 4.0, airspeed_kts: 150, altitude_ft: 0, flapsDeg: 0 },
  },
  custom_glb: {
    id: 'custom_glb',
    name: 'Custom .glb Model',
    category: 'Commercial',
    description:
      'User-uploaded 3D GLB mesh analyzed and calibrated server-side via 3D PCA and geometric surface analysis.',
    wingspan: PRESET_PLANFORMS.custom_glb.wingspan_m,
    wingArea_m2: PRESET_PLANFORMS.custom_glb.wingArea_m2,
    chord:
      PRESET_PLANFORMS.custom_glb.wingArea_m2 / PRESET_PLANFORMS.custom_glb.wingspan_m,
    sweepDeg: PRESET_PLANFORMS.custom_glb.sweepDeg,
    oswaldEfficiency: PRESET_PLANFORMS.custom_glb.oswaldEfficiency,
    thicknessRatio: PRESET_PLANFORMS.custom_glb.thicknessRatio,
    camberRatio: PRESET_PLANFORMS.custom_glb.camberRatio,
    stallAngle: PRESET_PLANFORMS.custom_glb.stallAngleDeg,
    cl0: PRESET_PLANFORMS.custom_glb.cl0,
    alphaZeroLift: PRESET_PLANFORMS.custom_glb.alphaZeroLiftDeg,
    clMax: PRESET_PLANFORMS.custom_glb.clMax,
    cd0: PRESET_PLANFORMS.custom_glb.cd0,
    flapCapable: PRESET_PLANFORMS.custom_glb.flapCapable,
    supersonicCapable: PRESET_PLANFORMS.custom_glb.supersonicCapable,
    hasGlbModel: true,
    nominalTestPoint: { aoaDeg: 4.0, airspeed_kts: 250, altitude_ft: 5000, flapsDeg: 0 },
  },
  concorde: {
    id: 'concorde',
    name: 'Concorde (SST Cruiser)',
    category: 'Supersonic',
    description:
      'Slender ogival delta wing optimized for Mach 2.04 cruise. Sharp leading edge producing sharp Mach shockwaves.',
    wingspan: PRESET_PLANFORMS.concorde.wingspan_m,
    wingArea_m2: PRESET_PLANFORMS.concorde.wingArea_m2,
    chord: PRESET_PLANFORMS.concorde.wingArea_m2 / PRESET_PLANFORMS.concorde.wingspan_m,
    sweepDeg: PRESET_PLANFORMS.concorde.sweepDeg,
    oswaldEfficiency: PRESET_PLANFORMS.concorde.oswaldEfficiency,
    thicknessRatio: PRESET_PLANFORMS.concorde.thicknessRatio,
    camberRatio: PRESET_PLANFORMS.concorde.camberRatio,
    stallAngle: PRESET_PLANFORMS.concorde.stallAngleDeg,
    cl0: PRESET_PLANFORMS.concorde.cl0,
    alphaZeroLift: PRESET_PLANFORMS.concorde.alphaZeroLiftDeg,
    clMax: PRESET_PLANFORMS.concorde.clMax,
    cd0: PRESET_PLANFORMS.concorde.cd0,
    flapCapable: PRESET_PLANFORMS.concorde.flapCapable,
    supersonicCapable: PRESET_PLANFORMS.concorde.supersonicCapable,
    glbPath: '/models/concorde_free_with_interior.glb',
    hasGlbModel: true,
    referenceWeight_N: 1_815_000,
    nominalTestPoint: { aoaDeg: 3.0, airspeed_kts: 450, altitude_ft: 25000, flapsDeg: 0 },
  },
  cylinder: {
    id: 'cylinder',
    name: 'Circular Cylinder (Bluff Body)',
    category: 'Bluff Body',
    description:
      'Classic fluid dynamics baseline object showcasing symmetric boundary layer separation and von Kármán vortex streets.',
    wingspan: PRESET_PLANFORMS.cylinder.wingspan_m,
    wingArea_m2: PRESET_PLANFORMS.cylinder.wingArea_m2,
    chord: PRESET_PLANFORMS.cylinder.wingArea_m2 / PRESET_PLANFORMS.cylinder.wingspan_m,
    sweepDeg: PRESET_PLANFORMS.cylinder.sweepDeg,
    oswaldEfficiency: PRESET_PLANFORMS.cylinder.oswaldEfficiency,
    thicknessRatio: PRESET_PLANFORMS.cylinder.thicknessRatio,
    camberRatio: PRESET_PLANFORMS.cylinder.camberRatio,
    stallAngle: PRESET_PLANFORMS.cylinder.stallAngleDeg,
    cl0: PRESET_PLANFORMS.cylinder.cl0,
    alphaZeroLift: PRESET_PLANFORMS.cylinder.alphaZeroLiftDeg,
    clMax: PRESET_PLANFORMS.cylinder.clMax,
    cd0: PRESET_PLANFORMS.cylinder.cd0,
    flapCapable: PRESET_PLANFORMS.cylinder.flapCapable,
    supersonicCapable: PRESET_PLANFORMS.cylinder.supersonicCapable,
    nominalTestPoint: { aoaDeg: 0.0, airspeed_kts: 140, altitude_ft: 1000, flapsDeg: 0 },
  },
};

export const VALID_MODEL_TYPES: readonly AircraftModelType[] = [
  'f22',
  'airliner',
  'naca2412',
  'naca0012',
  'validation_wing',
  'custom_airfoil',
  'custom_glb',
  'concorde',
  'cylinder',
];

export interface CustomAirfoilOverride {
  name: string;
  coords?: [number, number][];
  cl0: number;
  alphaZeroLift: number;
  clMax: number;
  cd0: number;
  stallAngle: number;
}

export interface CustomGlbOverride {
  fileName: string;
  calibration: AeroCalibration;
  bounds?: BoundingBoxDims | null;
}

/**
 * Pure, stateless resolver that produces an immutable AircraftModelConfig
 * for a request without mutating any shared module global.
 */
export function resolveAircraftConfig(
  modelType: AircraftModelType,
  customAirfoil?: CustomAirfoilOverride | null,
  customGlb?: CustomGlbOverride | null
): { config: AircraftModelConfig; customCalibration: AeroCalibration | null; customCoords: [number, number][] } {
  const base = AIRCRAFT_MODELS[modelType] ?? AIRCRAFT_MODELS.f22;

  if (modelType === 'custom_airfoil' && customAirfoil) {
    const coords = Array.isArray(customAirfoil.coords) ? customAirfoil.coords : [];
    let minY = Infinity;
    let maxY = -Infinity;
    for (const pt of coords) {
      if (Array.isArray(pt) && Number.isFinite(pt[1])) {
        if (pt[1] < minY) minY = pt[1];
        if (pt[1] > maxY) maxY = pt[1];
      }
    }
    const estThickness =
      coords.length >= 4 && Number.isFinite(maxY - minY)
        ? Math.max(0.04, Math.min(0.28, maxY - minY))
        : base.thicknessRatio;
    const estCamber = Math.max(0, Math.min(0.08, Math.abs(customAirfoil.cl0) / (2 * Math.PI * 1.8)));

    return {
      config: {
        ...base,
        name: `${customAirfoil.name || 'Custom'} (2D Lab 3D Wing)`,
        cl0: customAirfoil.cl0,
        alphaZeroLift: customAirfoil.alphaZeroLift,
        clMax: customAirfoil.clMax,
        cd0: customAirfoil.cd0,
        stallAngle: customAirfoil.stallAngle,
        thicknessRatio: Number(estThickness.toFixed(3)),
        camberRatio: Number(estCamber.toFixed(4)),
      },
      customCalibration: null,
      customCoords: coords,
    };
  }

  if (modelType === 'custom_glb' && customGlb) {
    const cal = customGlb.calibration ?? DEFAULT_CALIBRATION;
    const bounds = customGlb.bounds ?? undefined;
    const cleanName = customGlb.fileName.replace(/\.glb$/i, '').trim() || 'Custom 3D Model';
    const classLabel = formatModelClassLabel(cal.modelClass);

    const spanRatio = bounds
      ? Math.max(0.35, Math.min(2.4, bounds.z / Math.max(0.25, bounds.x)))
      : 1.0;
    const refChord =
      cal.modelClass === 'glider'
        ? 1.8
        : cal.modelClass === 'car' || cal.modelClass === 'bluff_body'
          ? 4.2
          : 4.0;
    const refSpan =
      cal.modelClass === 'glider'
        ? 18.0
        : cal.modelClass === 'rocket' || cal.modelClass === 'bluff_body'
          ? 2.6
          : cal.modelClass === 'car'
            ? 2.2
            : Math.max(4.5, Math.min(36.0, refChord * spanRatio * 2.4));

    const slopePerRad = Math.max(0.5, cal.liftSlope);
    const clMax =
      cal.stallAngleDeg > 0
        ? Number(
            Math.max(
              0.3,
              Math.min(2.6, cal.cl0 + slopePerRad * ((cal.stallAngleDeg * Math.PI) / 180) * 0.88)
            ).toFixed(2)
          )
        : 0.25;

    const zeroLiftAlphaDeg =
      slopePerRad > 0.2
        ? Number((-(cal.cl0 / slopePerRad) * (180 / Math.PI)).toFixed(2))
        : 0;

    const category: AircraftModelConfig['category'] =
      cal.modelClass === 'delta_fighter'
        ? 'Fighter'
        : cal.modelClass === 'bluff_body' || cal.modelClass === 'car'
          ? 'Bluff Body'
          : cal.modelClass === 'rocket'
            ? 'Supersonic'
            : 'Commercial';

    const wingspan = Number(refSpan.toFixed(2));
    const wingArea_m2 = Number((refSpan * refChord).toFixed(2));
    const chord = Number((wingArea_m2 / wingspan).toFixed(3));

    return {
      config: {
        ...base,
        name: `${cleanName} (${classLabel})`,
        category,
        description: `Uploaded 3D .glb calibrated as ${classLabel}. Nose aligned to -X, Oswald e=${cal.oswaldEfficiency.toFixed(2)}, CLα=${cal.liftSlope.toFixed(2)} rad⁻¹.`,
        wingspan,
        wingArea_m2,
        chord,
        sweepDeg:
          cal.modelClass === 'delta_fighter' ? 48 : cal.modelClass === 'airliner' ? 30 : 12,
        oswaldEfficiency: cal.oswaldEfficiency,
        thicknessRatio:
          cal.modelClass === 'delta_fighter' ? 0.06 : cal.modelClass === 'glider' ? 0.14 : 0.10,
        camberRatio: Math.max(0, Math.min(0.05, Math.abs(cal.cl0) * 0.08)),
        stallAngle: cal.stallAngleDeg,
        cl0: cal.cl0,
        alphaZeroLift: zeroLiftAlphaDeg,
        clMax,
        cd0: cal.cd0,
        supersonicCapable:
          cal.modelClass === 'delta_fighter' ||
          cal.modelClass === 'rocket' ||
          cal.cruiseSpeedMs >= 300,
      },
      customCalibration: cal,
      customCoords: [],
    };
  }

  return {
    config: base,
    customCalibration: null,
    customCoords: [],
  };
}

export function getEffectiveStallAnglesFromConfig(
  config: AircraftModelConfig,
  flapDeg = 0
): { posStallAngle: number; negStallAngle: number } {
  if (config.stallAngle <= 0) {
    return { posStallAngle: 0, negStallAngle: 0 };
  }
  const effectiveFlap = config.flapCapable ? flapDeg : 0;
  const posStallAngle = Math.max(4, config.stallAngle - (effectiveFlap > 15 ? 2.5 : 0));
  const isSymmetric = config.cl0 === 0 && effectiveFlap === 0;
  const negStallAngle = isSymmetric
    ? posStallAngle
    : Number((posStallAngle * 0.8).toFixed(1));
  return { posStallAngle, negStallAngle };
}

export function clampAoaForModel(
  modelType: AircraftModelType,
  aoaDeg: number,
  customCalibration?: AeroCalibration | null
): number {
  const minAoa =
    modelType === 'custom_glb' && customCalibration ? customCalibration.aoaMinDeg : -20;
  const maxAoa =
    modelType === 'custom_glb' && customCalibration ? customCalibration.aoaMaxDeg : 35;
  return Math.max(minAoa, Math.min(maxAoa, aoaDeg));
}

export function getNominalPresetState(
  modelType: AircraftModelType,
  customCalibration?: AeroCalibration | null
): { angle_of_attack: number; airspeed_kts: number; altitude_ft: number; flaps_deg: number } {
  if (modelType === 'custom_glb' && customCalibration) {
    const suggestedKts = Math.max(
      20,
      Math.min(1200, Math.round(customCalibration.cruiseSpeedMs * 1.94384))
    );
    const suggestedAoa = Math.max(
      customCalibration.aoaMinDeg,
      Math.min(
        customCalibration.aoaMaxDeg,
        customCalibration.stallAngleDeg > 0 ? Math.min(4, customCalibration.aoaMaxDeg) : 0
      )
    );
    return {
      angle_of_attack: suggestedAoa,
      airspeed_kts: suggestedKts,
      altitude_ft: 5000,
      flaps_deg: 0,
    };
  }
  const config = AIRCRAFT_MODELS[modelType] ?? AIRCRAFT_MODELS.f22;
  const nominal = config.nominalTestPoint ?? {
    aoaDeg: 4.0,
    airspeed_kts: 150,
    altitude_ft: 0,
    flapsDeg: 0,
  };
  return {
    angle_of_attack: nominal.aoaDeg,
    airspeed_kts: nominal.airspeed_kts,
    altitude_ft: nominal.altitude_ft,
    flaps_deg: config.flapCapable ? nominal.flapsDeg ?? 0 : 0,
  };
}
