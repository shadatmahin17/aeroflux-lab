import type {
  AeroTelemetry,
  AircraftModelConfig,
  AircraftModelType,
  ChordwiseCpStation,
} from '../../src/types/aerodynamics.ts';
import {
  AIRCRAFT_MODELS,
  getEffectiveStallAnglesFromConfig,
  resolveAircraftConfig,
  type CustomAirfoilOverride,
  type CustomGlbOverride,
} from '../../src/shared/aircraftCatalog.ts';
import type {
  BenchmarkMatchResponse,
  Envelope3DRequest,
  Envelope3DResponse,
  EnvelopeCellDto,
  EnvelopeDragRowDto,
  LearningEvalRequest,
  LearningEvalResponse,
  PolarSweepPoint,
  Solve3DRequest,
  Solve3DResponse,
} from '../../src/shared/cfdContracts.ts';
import {
  alphaSweep,
  type AlphaSweepResult,
  computeChordwiseCpAndLift,
  computeDimensionlessAndGuardrails,
  computeFiniteWingAerodynamics,
  computeFlatPlateSkinFriction,
  computeHelmboldLiftCurveSlopeRad,
  computeISA,
  computeSeparationOnset,
  computeTotalDrag,
  ISA_CONSTANTS,
  SOLVER_LABEL_3D,
} from './aeroPhysics.ts';
import {
  buildBenchmarkOverlayPayload,
  convert2DBenchmarkToFiniteWing,
  getBenchmarkCpStations,
  NACA_BENCHMARKS,
} from './nacaBenchmarks.ts';

export function getAtmosphere(altitude_ft: number) {
  const altM = Math.max(
    0,
    Math.min(ISA_CONSTANTS.MAX_ALTITUDE_M, altitude_ft * ISA_CONSTANTS.FT_TO_M)
  );
  const isa = computeISA(altM);
  return {
    ...isa,
    speedOfSound_kts: isa.speedOfSound_ms / ISA_CONSTANTS.KTS_TO_MS,
  };
}

export function computeBenchmarkMatchConditions(
  modelType: 'naca0012' | 'naca2412' | 'validation_wing',
  targetRe = 3_000_000,
  targetMach = 0.15
): BenchmarkMatchResponse {
  const chord = AIRCRAFT_MODELS[modelType].chord;
  let lo = 0;
  let hi: number = ISA_CONSTANTS.MAX_ALTITUDE_M;
  for (let i = 0; i < 40; i++) {
    const mid = 0.5 * (lo + hi);
    const isa = computeISA(mid);
    const v = targetMach * isa.speedOfSound_ms;
    const re = (isa.density_kg_m3 * v * chord) / isa.dynamicViscosity_Pa_s;
    if (re > targetRe) lo = mid;
    else hi = mid;
  }
  const bestM = 0.5 * (lo + hi);
  const isaBest = computeISA(bestM);
  const vBest = targetMach * isaBest.speedOfSound_ms;
  const altitude_ft = Math.round(bestM / ISA_CONSTANTS.FT_TO_M);
  const airspeed_kts = Number((vBest / ISA_CONSTANTS.KTS_TO_MS).toFixed(1));
  const clampedM = Math.max(
    0,
    Math.min(ISA_CONSTANTS.MAX_ALTITUDE_M, altitude_ft * ISA_CONSTANTS.FT_TO_M)
  );
  const isaFinal = computeISA(clampedM);
  const vFinal = airspeed_kts * ISA_CONSTANTS.KTS_TO_MS;
  return {
    altitude_ft,
    airspeed_kts,
    actualRe: Math.round((isaFinal.density_kg_m3 * vFinal * chord) / isaFinal.dynamicViscosity_Pa_s),
    actualMach: Number((vFinal / isaFinal.speedOfSound_ms).toFixed(3)),
  };
}

export function solveAeroStateSI(
  type: AircraftModelType,
  aoaDeg: number,
  airspeedMs: number,
  altitudeM: number,
  flapDeg: number,
  customAirfoil?: CustomAirfoilOverride | null,
  customGlb?: CustomGlbOverride | null
): { resolvedModel: AircraftModelConfig; telemetry: AeroTelemetry; cpStations: ChordwiseCpStation[] } {
  const { config, customCalibration } = resolveAircraftConfig(type, customAirfoil, customGlb);
  const clampedAltM = Math.max(0, Math.min(ISA_CONSTANTS.MAX_ALTITUDE_M, altitudeM));
  const safeAirspeedMs = Math.max(0.1, airspeedMs);

  const wingArea_m2 = config.wingArea_m2;
  const meanChord_m = wingArea_m2 / config.wingspan;
  const aspectRatio = (config.wingspan * config.wingspan) / Math.max(1e-4, wingArea_m2);

  const isa = computeISA(clampedAltM);
  const dim = computeDimensionlessAndGuardrails({
    density_kg_m3: isa.density_kg_m3,
    dynamicViscosity_Pa_s: isa.dynamicViscosity_Pa_s,
    speedOfSound_ms: isa.speedOfSound_ms,
    velocity_ms: safeAirspeedMs,
    chord_m: meanChord_m,
  });

  const mach = dim.mach;
  const rho = isa.density_kg_m3;
  const dynP = dim.dynamicPressure_Pa;
  const reynolds = dim.reynolds;

  const customCal = type === 'custom_glb' ? customCalibration : null;
  const oswaldEfficiency = Math.max(
    0.1,
    Math.min(1.0, customCal ? customCal.oswaldEfficiency : config.oswaldEfficiency)
  );

  const effectiveFlap = config.flapCapable ? Math.max(0, flapDeg) : 0;
  const flapLiftBonus = config.flapCapable ? (effectiveFlap / 40) * 0.45 : 0;
  const flapDragBonus = config.flapCapable ? Math.pow(effectiveFlap / 40, 2) * 0.08 : 0;

  const { posStallAngle, negStallAngle } = getEffectiveStallAnglesFromConfig(config, effectiveFlap);
  const isStalled =
    config.stallAngle > 0 &&
    (aoaDeg >= posStallAngle || aoaDeg <= -negStallAngle);
  const degPastStall = isStalled
    ? Math.max(0, aoaDeg >= 0 ? aoaDeg - posStallAngle : -aoaDeg - negStallAngle)
    : 0;
  const stallMargin =
    config.stallAngle > 0
      ? Math.min(posStallAngle - aoaDeg, aoaDeg - -negStallAngle)
      : 90;

  const sep = computeSeparationOnset({
    aoaDeg,
    posStallAngle,
    negStallAngle,
    reynolds,
    isBluffCylinder: type === 'cylinder',
  });

  let cl = 0;
  let clAlphaPerRad = 0;
  const cd0 = config.cd0 + flapDragBonus;
  let cdSep = 0;
  let cdWave = 0;

  if (type === 'cylinder') {
    cl = 0.05 * Math.sin((aoaDeg * Math.PI) / 180);
    cdSep = 0.1 * Math.sin(Math.abs(aoaDeg * 0.1));
  } else {
    clAlphaPerRad = customCal
      ? customCal.liftSlope
      : computeHelmboldLiftCurveSlopeRad(aspectRatio, config.sweepDeg, mach, 0.95);
    const liftSlopePerDeg = clAlphaPerRad * (Math.PI / 180);

    const thinAirfoilSlopePerDeg = (2 * Math.PI * Math.PI) / 180;
    const alphaZeroLift =
      config.alphaZeroLift ?? -(config.cl0 / thinAirfoilSlopePerDeg);

    const linearCl = (aoa: number) =>
      liftSlopePerDeg * (aoa - alphaZeroLift) + flapLiftBonus;

    const clMaxEff = config.clMax + flapLiftBonus;
    const isSymmetric = config.cl0 === 0 && (config.alphaZeroLift ?? 0) === 0 && effectiveFlap === 0;
    const clMinEff = isSymmetric ? -config.clMax : -config.clMax * 0.85 + flapLiftBonus * 0.5;

    if (sep.xSeparationUpper >= 0.999) {
      cl = Math.max(clMinEff, Math.min(clMaxEff, linearCl(aoaDeg)));
    } else {
      const attachedCl = linearCl(aoaDeg);
      const kirchhoffCl = attachedCl * sep.kirchhoffLiftFactor;
      const aoaRad = (aoaDeg * Math.PI) / 180;
      const postStallPlateCl = 1.05 * Math.sin(2 * aoaRad);
      const plateBlend =
        sep.xSeparationUpper < 0.55
          ? Math.min(1, (0.55 - sep.xSeparationUpper) / 0.41)
          : 0;
      const blendedCl =
        kirchhoffCl * (1 - 0.55 * plateBlend) + postStallPlateCl * (0.55 * plateBlend);
      cl = Math.max(clMinEff, Math.min(clMaxEff, blendedCl));
    }

    const wakeGain = customCal ? 0.6 + customCal.wakeTurbulenceOnset * 0.8 : 1.0;
    cdSep =
      sep.separationIntensity > 0
        ? Math.min(0.98, Math.pow(sep.separationIntensity, 1.65) * 0.72 * wakeGain)
        : 0;

    const mCrit = config.supersonicCapable ? 0.92 : 0.78;
    if (mach > 0.7 && mach > mCrit) {
      if (mach <= 1.05) {
        cdWave = 0.04 * Math.pow((mach - mCrit) / (1.05 - mCrit), 2);
      } else {
        cdWave = 0.035 / Math.sqrt(Math.max(0.01, Math.pow(mach, 2) - 1));
      }
    }
  }

  const finiteWing = computeFiniteWingAerodynamics({
    wingspan_m: config.wingspan,
    wingArea_m2,
    oswaldEfficiency,
    cl,
    velocity_ms: safeAirspeedMs,
    density_kg_m3: rho,
  });

  const cdTotalRaw = computeTotalDrag({
    cd0,
    cdi: finiteWing.cdi,
    cdSep,
    cdWave,
  });

  const cpResult = computeChordwiseCpAndLift({
    targetCl: cl,
    aoaDeg,
    mach,
    reynolds,
    thicknessRatio: config.thicknessRatio,
    camberRatio: config.camberRatio ?? 0.015,
    flapsDeg: effectiveFlap,
    xSeparationUpper: sep.xSeparationUpper,
    isStalled,
    degPastStall,
    isBluffCylinder: type === 'cylinder',
  });

  const flatPlateRef = computeFlatPlateSkinFriction(Math.max(1e3, reynolds));

  const kuttaLift_N =
    rho * safeAirspeedMs * finiteWing.equivalentCirculation_m2_s * config.wingspan;
  const pressureLiftCheckRaw_N = dynP * wingArea_m2 * cpResult.clIntegratedRaw;

  const lift_N = finiteWing.lift_N;
  const drag_N = cdTotalRaw * dynP * wingArea_m2;
  const ldRatioRaw = cdTotalRaw > 1e-8 ? cl / cdTotalRaw : 0;

  const isPureAirfoil =
    type === 'naca0012' ||
    type === 'naca2412' ||
    type === 'validation_wing' ||
    type === 'custom_airfoil';

  const loadFactor_nz = config.referenceWeight_N
    ? Number((lift_N / config.referenceWeight_N).toFixed(2))
    : undefined;

  const outOfRangeMetrics: string[] = [];
  if (mach > 0.7) outOfRangeMetrics.push(`M = ${mach.toFixed(2)} > 0.70`);
  if (reynolds < 100_000) outOfRangeMetrics.push(`Re = ${Math.round(reynolds).toLocaleString()} < 1e5`);
  if (isStalled) outOfRangeMetrics.push('Post-Stall Separated AoA');
  if (type === 'cylinder') outOfRangeMetrics.push('Bluff-Body Vortex Street');
  const isModelValid = outOfRangeMetrics.length === 0;
  const modelValidity = {
    isValid: isModelValid,
    reason: isModelValid
      ? 'Within Subsonic Attached VLM Envelope (M ≤ 0.70, Re ≥ 1×10⁵)'
      : `Out of Subsonic Attached VLM Envelope (${outOfRangeMetrics.join(' · ')})`,
    outOfRangeMetrics,
  };

  let flowState: AeroTelemetry['flowState'] = 'Laminar';
  if (mach >= 1.2) {
    flowState = 'Supersonic Wave';
  } else if (mach >= 0.85) {
    flowState = 'Transonic Shock';
  } else if (isStalled && (degPastStall > 4 || sep.xSeparationUpper < 0.45)) {
    flowState = 'Deep Stall';
  } else if (isStalled || sep.xSeparationUpper < 0.92) {
    flowState = 'Incipient Stall';
  } else if (cpResult.boundaryLayerRegime !== 'Fully Laminar') {
    flowState = 'Attached Turbulent';
  } else {
    flowState = 'Laminar';
  }

  return {
    resolvedModel: config,
    telemetry: {
      cl: Number(cl.toFixed(3)),
      cd: Number(cdTotalRaw.toFixed(4)),
      ldRatio: Number(ldRatioRaw.toFixed(2)),
      lift_N: Math.round(lift_N),
      drag_N: Math.round(drag_N),
      reynolds: Math.round(reynolds),
      reynoldsRegime: dim.reynoldsRegime,
      reynoldsRegimeLabel: dim.reynoldsRegimeLabel,
      mach: Number(mach.toFixed(3)),
      knudsen: dim.knudsen,
      dynamic_pressure_pa: Math.round(dynP),
      air_density_kg_m3: Number(rho.toFixed(4)),

      altitude_m: Number(isa.altitude_m.toFixed(1)),
      airspeed_ms: Number(safeAirspeedMs.toFixed(2)),
      temperature_K: Number(isa.temperature_K.toFixed(2)),
      pressure_Pa: Math.round(isa.pressure_Pa),
      dynamic_viscosity_Pa_s: isa.dynamicViscosity_Pa_s,
      speed_of_sound_ms: Number(isa.speedOfSound_ms.toFixed(2)),
      prandtlGlauertFactor: Number(dim.prandtlGlauertFactor.toFixed(3)),
      compressibilityRegime: dim.compressibilityRegime,
      continuumValid: dim.continuumValid,
      regimeWarnings: dim.regimeWarnings,

      clUpper: cpResult.clUpper,
      clLower: cpResult.clLower,
      suctionPercentage: cpResult.suctionPercentage,
      compressionPercentage: cpResult.compressionPercentage,
      surfacePressureSplitMode: isPureAirfoil ? 'integrated-surrogate-cp' : 'illustrative-split',
      kuttaTeDeltaCp: cpResult.kuttaTeDeltaCp,
      equivalentCirculation_m2_s: Number(finiteWing.equivalentCirculation_m2_s.toFixed(2)),
      ellipticRootCirculation_m2_s: Number(finiteWing.ellipticRootCirculation_m2_s.toFixed(2)),
      boundCirculation_m2_s: Number(finiteWing.equivalentCirculation_m2_s.toFixed(2)),
      kuttaLift_N: Math.round(kuttaLift_N),
      pressureLiftCheck_N: Math.round(pressureLiftCheckRaw_N),

      wingArea_m2,
      meanChord_m: Number(meanChord_m.toFixed(4)),
      sweepDeg: config.sweepDeg,
      liftCurveSlope_per_rad: Number(clAlphaPerRad.toFixed(4)),
      aspectRatio: Number(finiteWing.aspectRatio.toFixed(2)),
      oswaldEfficiency: Number(oswaldEfficiency.toFixed(3)),
      inducedAlpha_deg: Number(finiteWing.inducedAlpha_deg.toFixed(2)),
      downwashAngle_deg: Number(finiteWing.downwashAngle_deg.toFixed(2)),

      cd0: Number(cd0.toFixed(4)),
      cdi: Number(finiteWing.cdi.toFixed(4)),
      cdSep: Number(cdSep.toFixed(4)),
      cdWave: Number(cdWave.toFixed(4)),

      xTransitionUpper: cpResult.xTransitionUpper,
      xTransitionLower: cpResult.xTransitionLower,
      xSeparationUpper: cpResult.separationXc,
      stagnationXc: cpResult.stagnationXc,
      skinFrictionDrag_cdf: Number(flatPlateRef.turbulentWingCdf.toFixed(5)),
      laminarFlatPlateCfMean: Number(flatPlateRef.laminarMeanCf.toFixed(5)),
      turbulentFlatPlateCfMean: Number(flatPlateRef.turbulentMeanCf.toFixed(5)),
      maxAdversePressureGrad: cpResult.maxAdversePressureGrad,
      boundaryLayerRegime: cpResult.boundaryLayerRegime,

      isStalled,
      stallMargin: Number(stallMargin.toFixed(1)),
      flowState,
      solverModel: SOLVER_LABEL_3D,
      loadFactor_nz,
      modelValidity,
      rawSI: {
        temperature_K: isa.temperature_K,
        pressure_Pa: isa.pressure_Pa,
        density_kg_m3: rho,
        dynamicViscosity_Pa_s: isa.dynamicViscosity_Pa_s,
        speedOfSound_ms: isa.speedOfSound_ms,
        velocity_ms: safeAirspeedMs,
        dynamicPressure_Pa: dynP,
        reynolds,
        mach,
        knudsen: dim.knudsen,
        prandtlGlauertFactor: dim.prandtlGlauertFactor,
        wingArea_m2,
        meanChord_m,
        aspectRatio: finiteWing.aspectRatio,
        clAlpha_per_rad: clAlphaPerRad,
        cl,
        cd0,
        cdi: finiteWing.cdi,
        cdSep,
        cdWave,
        cdTotal: cdTotalRaw,
        inducedAlpha_rad: finiteWing.inducedAlpha_rad,
        downwashAngle_rad: finiteWing.downwashAngle_rad,
        lift_N,
        drag_N,
        ldRatio: ldRatioRaw,
        pressureLiftCheck_N: pressureLiftCheckRaw_N,
        cpIntegratedCl: cpResult.clIntegratedRaw,
      },
    },
    cpStations: cpResult.stations,
  };
}

export function calculateAeroTelemetry(
  type: AircraftModelType,
  aoaDeg: number,
  airspeedKts: number,
  altitudeFt: number,
  flapDeg: number,
  customAirfoil?: CustomAirfoilOverride | null,
  customGlb?: CustomGlbOverride | null
): AeroTelemetry {
  return solveAeroStateSI(
    type,
    aoaDeg,
    airspeedKts * ISA_CONSTANTS.KTS_TO_MS,
    altitudeFt * ISA_CONSTANTS.FT_TO_M,
    flapDeg,
    customAirfoil,
    customGlb
  ).telemetry;
}

export function computeSectionCpProfile(
  type: AircraftModelType,
  aoaDeg: number,
  airspeedKts: number,
  altitudeFt: number,
  flapDeg: number,
  customAirfoil?: CustomAirfoilOverride | null,
  customGlb?: CustomGlbOverride | null
): ChordwiseCpStation[] {
  return solveAeroStateSI(
    type,
    aoaDeg,
    airspeedKts * ISA_CONSTANTS.KTS_TO_MS,
    altitudeFt * ISA_CONSTANTS.FT_TO_M,
    flapDeg,
    customAirfoil,
    customGlb
  ).cpStations;
}

export function computeModelAlphaSweep(
  type: AircraftModelType,
  airspeedMs: number,
  altitudeM: number,
  flapDeg = 0,
  customAirfoil?: CustomAirfoilOverride | null,
  customGlb?: CustomGlbOverride | null
): AlphaSweepResult {
  const { config, customCalibration } = resolveAircraftConfig(type, customAirfoil, customGlb);
  const customCal = type === 'custom_glb' ? customCalibration : null;
  return alphaSweep({
    modelType: type,
    planform: {
      wingspan_m: config.wingspan,
      wingArea_m2: config.wingArea_m2,
      sweepDeg: config.sweepDeg,
      oswaldEfficiency: customCal ? customCal.oswaldEfficiency : config.oswaldEfficiency,
      cd0: config.cd0,
      thicknessRatio: config.thicknessRatio,
      camberRatio: config.camberRatio ?? 0.015,
      stallAngleDeg: config.stallAngle,
      cl0: config.cl0,
      alphaZeroLiftDeg: config.alphaZeroLift ?? 0,
      clMax: config.clMax,
      flapCapable: config.flapCapable,
      supersonicCapable: config.supersonicCapable,
    },
    velocity_ms: airspeedMs,
    altitude_m: altitudeM,
    flapsDeg: flapDeg,
    alphaMinDeg: 0,
    alphaMaxDeg: 15,
    stepDeg: 0.2,
    customLiftSlopeRad: customCal ? customCal.liftSlope : undefined,
  });
}

interface CachedSweeps {
  polarSweep: PolarSweepPoint[];
  alphaSweep: AlphaSweepResult['points'];
}

const MAX_SWEEP_CACHE = 32;
const sweepCache = new Map<string, CachedSweeps>();

export function solve3DFull(req: Solve3DRequest): Solve3DResponse {
  const {
    modelType,
    angle_of_attack,
    airspeed_kts,
    altitude_ft,
    flaps_deg,
    customAirfoil = null,
    customGlb = null,
    includeSweeps = true,
  } = req;

  const airspeedMs = airspeed_kts * ISA_CONSTANTS.KTS_TO_MS;
  const altitudeM = Math.max(0, Math.min(ISA_CONSTANTS.MAX_ALTITUDE_M, altitude_ft * ISA_CONSTANTS.FT_TO_M));
  const { resolvedModel, telemetry, cpStations } = solveAeroStateSI(
    modelType,
    angle_of_attack,
    airspeedMs,
    altitudeM,
    flaps_deg,
    customAirfoil,
    customGlb
  );

  const effectiveStallAngles = getEffectiveStallAnglesFromConfig(
    resolvedModel,
    resolvedModel.flapCapable ? Math.max(0, flaps_deg) : 0
  );

  let polarSweep: PolarSweepPoint[] = [];
  let alphaSweepPts: AlphaSweepResult['points'] = [];

  if (includeSweeps) {
    const customFoilSig = customAirfoil
      ? `${customAirfoil.cl0}:${customAirfoil.alphaZeroLift}:${customAirfoil.clMax}:${customAirfoil.cd0}:${customAirfoil.stallAngle}`
      : 'none';
    const customGlbSig = customGlb
      ? `${customGlb.fileName}:${customGlb.calibration?.liftSlope ?? ''}:${customGlb.calibration?.oswaldEfficiency ?? ''}:${customGlb.calibration?.stallAngleDeg ?? ''}`
      : 'none';
    const sweepKey = `${modelType}|${airspeedMs.toFixed(3)}|${altitudeM.toFixed(1)}|${flaps_deg.toFixed(1)}|${customFoilSig}|${customGlbSig}`;

    const cached = sweepCache.get(sweepKey);
    if (cached) {
      sweepCache.delete(sweepKey);
      sweepCache.set(sweepKey, cached);
      polarSweep = cached.polarSweep;
      alphaSweepPts = cached.alphaSweep;
    } else {
      for (let a = -20; a <= 30.001; a += 1) {
        const aoa = Math.round(a);
        const res = solveAeroStateSI(
          modelType,
          aoa,
          airspeedMs,
          altitudeM,
          flaps_deg,
          customAirfoil,
          customGlb
        ).telemetry;
        polarSweep.push({
          aoa,
          cl: res.cl,
          cd: res.cd,
          ld: res.ldRatio,
        });
      }

      alphaSweepPts = computeModelAlphaSweep(
        modelType,
        airspeedMs,
        altitudeM,
        flaps_deg,
        customAirfoil,
        customGlb
      ).points;

      sweepCache.set(sweepKey, { polarSweep, alphaSweep: alphaSweepPts });
      while (sweepCache.size > MAX_SWEEP_CACHE) {
        const oldest = sweepCache.keys().next().value;
        if (oldest === undefined) break;
        sweepCache.delete(oldest);
      }
    }
  }

  const benchmark = buildBenchmarkOverlayPayload(
    modelType,
    telemetry,
    angle_of_attack,
    polarSweep
  );

  return {
    resolvedModel,
    telemetry,
    cpStations,
    polarSweep,
    alphaSweep: alphaSweepPts,
    effectiveStallAngles,
    benchmark,
  };
}

export function computeFlightEnvelopeMatrix(req: Envelope3DRequest): Envelope3DResponse {
  const speeds = [80, 140, 220, 320, 440, 560, 680, 820, 960, 1120, 1280];
  const altitudes = [0, 5000, 10000, 15000, 20000, 28000, 36000, 44000, 50000];
  const cells: EnvelopeCellDto[] = [];

  for (const altFt of altitudes) {
    const altM = Math.min(ISA_CONSTANTS.MAX_ALTITUDE_M, Math.max(0, altFt * ISA_CONSTANTS.FT_TO_M));
    for (const speedKts of speeds) {
      const pt = solveAeroStateSI(
        req.modelType,
        req.angle_of_attack,
        speedKts * ISA_CONSTANTS.KTS_TO_MS,
        altM,
        req.flaps_deg,
        req.customAirfoil,
        req.customGlb
      ).telemetry;
      cells.push({
        speedKts,
        altFt,
        mach: pt.mach,
        cl: pt.cl,
        cd: pt.cd,
        ldRatio: pt.ldRatio,
        qKpa: pt.dynamic_pressure_pa / 1000,
        isStalled: pt.isStalled,
      });
    }
  }

  const isoMachTargets = [0.3, 0.7, 1.0];
  const isoMachCurves = isoMachTargets.map((targetM) => {
    const pts: Array<{ speedKts: number; altFt: number }> = [];
    for (let altFt = 0; altFt <= 50000; altFt += 5000) {
      const altM = Math.min(ISA_CONSTANTS.MAX_ALTITUDE_M, altFt * ISA_CONSTANTS.FT_TO_M);
      const isa = computeISA(altM);
      const speedKts = (targetM * isa.speedOfSound_ms) / ISA_CONSTANTS.KTS_TO_MS;
      pts.push({ speedKts, altFt });
    }
    return { mach: targetM, pts };
  });

  const dragSweep: EnvelopeDragRowDto[] = [];
  const dragAltM = Math.min(ISA_CONSTANTS.MAX_ALTITUDE_M, Math.max(0, req.altitude_ft * ISA_CONSTANTS.FT_TO_M));
  const dragVelMs = req.airspeed_kts * ISA_CONSTANTS.KTS_TO_MS;
  for (let a = -20; a <= 30.001; a += 1) {
    const aoa = Math.round(a);
    const pt = solveAeroStateSI(
      req.modelType,
      aoa,
      dragVelMs,
      dragAltM,
      req.flaps_deg,
      req.customAirfoil,
      req.customGlb
    ).telemetry;
    dragSweep.push({
      aoa,
      cd0: pt.cd0,
      cdi: pt.cdi,
      cdSep: pt.cdSep,
      cdWave: pt.cdWave,
      cdTotal: pt.cd,
      ldRatio: pt.ldRatio,
      cl: pt.cl,
    });
  }

  return {
    speeds,
    altitudes,
    cells,
    isoMachCurves,
    dragSweep,
  };
}

export function evaluateLearningModule(req: LearningEvalRequest): LearningEvalResponse {
  if (req.module === 'atmosphere') {
    const altM =
      req.altitude_m !== undefined
        ? Math.max(0, Math.min(ISA_CONSTANTS.MAX_ALTITUDE_M, req.altitude_m))
        : Math.max(0, Math.min(ISA_CONSTANTS.MAX_ALTITUDE_M, (req.altitude_ft ?? 0) * ISA_CONSTANTS.FT_TO_M));
    const velMs =
      req.velocity_ms !== undefined
        ? Math.max(0.1, req.velocity_ms)
        : Math.max(0.1, (req.airspeed_kts ?? 350) * ISA_CONSTANTS.KTS_TO_MS);
    const chordM = Math.max(0.05, req.chord_m ?? 1.5);

    const sea = computeISA(0);
    const isa = computeISA(altM);
    const dim = computeDimensionlessAndGuardrails({
      density_kg_m3: isa.density_kg_m3,
      dynamicViscosity_Pa_s: isa.dynamicViscosity_Pa_s,
      speedOfSound_ms: isa.speedOfSound_ms,
      velocity_ms: velMs,
      chord_m: chordM,
    });

    const isaProfile: Array<{
      hKm: number;
      tempK: number;
      densityRatio: number;
      pressureRatio: number;
    }> = [];
    for (let h = 0; h <= 20000; h += 500) {
      const s = computeISA(h);
      isaProfile.push({
        hKm: h / 1000,
        tempK: Number(s.temperature_K.toFixed(2)),
        densityRatio: Number((s.density_kg_m3 / sea.density_kg_m3).toFixed(4)),
        pressureRatio: Number((s.pressure_Pa / sea.pressure_Pa).toFixed(4)),
      });
    }

    return {
      module: 'atmosphere',
      atmosphere: {
        altitude_m: isa.altitude_m,
        temperature_K: isa.temperature_K,
        pressure_Pa: isa.pressure_Pa,
        density_kg_m3: isa.density_kg_m3,
        dynamicViscosity_Pa_s: isa.dynamicViscosity_Pa_s,
        speedOfSound_ms: isa.speedOfSound_ms,
        speedOfSound_kts: isa.speedOfSound_ms / ISA_CONSTANTS.KTS_TO_MS,
        densityRatioSeaLevel: Number((isa.density_kg_m3 / sea.density_kg_m3).toFixed(4)),
      },
      dimensionless: {
        mach: dim.mach,
        reynolds: dim.reynolds,
        knudsen: dim.knudsen,
        dynamicPressure_Pa: dim.dynamicPressure_Pa,
        prandtlGlauertFactor: dim.prandtlGlauertFactor,
        compressibilityRegime: dim.compressibilityRegime,
        reynoldsRegime: dim.reynoldsRegime,
        reynoldsRegimeLabel: dim.reynoldsRegimeLabel,
        continuumValid: dim.continuumValid,
        regimeWarnings: dim.regimeWarnings,
      },
      isaProfile,
    };
  }

  if (req.module === 'benchmark-match') {
    const mType =
      req.modelType === 'naca0012' || req.modelType === 'naca2412'
        ? req.modelType
        : 'validation_wing';
    const match = computeBenchmarkMatchConditions(
      mType,
      req.targetRe ?? 3_000_000,
      req.targetMach ?? 0.15
    );
    return {
      module: 'benchmark-match',
      benchmarkMatch: match,
    };
  }

  if (req.module === 'lifting-line') {
    const foilKey: 'naca0012' | 'naca2412' =
      req.foilId === 'naca0012' || req.modelType === 'naca0012' ? 'naca0012' : 'naca2412';
    const dataset = NACA_BENCHMARKS[foilKey];
    const ar = Math.max(1.5, Math.min(24, req.aspectRatio ?? 6.88));
    const oswald = Math.max(0.45, Math.min(1.0, req.oswaldEfficiency ?? 0.82));
    const cd0 = Math.max(0.001, Math.min(0.5, req.cd0 ?? 0.008));
    const aoaDeg = req.aoa_deg ?? 6.0;

    const attachedPoints = dataset.polar.filter((pt) => pt.aoa >= -10 && pt.aoa <= 15);
    const sweep3d = attachedPoints.map((pt) => {
      const conv = convert2DBenchmarkToFiniteWing(pt, ar, oswald);
      const cd3d = cd0 + (conv.cl3d * conv.cl3d) / (Math.PI * oswald * ar);
      return {
        aoa: pt.aoa,
        cl2d: pt.cl2d,
        cd2d: pt.cd2d,
        cl3d: conv.cl3d,
        cd3d: Number(cd3d.toFixed(4)),
      };
    });

    let cl2dOp = 0;
    for (let i = 0; i < sweep3d.length - 1; i++) {
      const a = sweep3d[i];
      const b = sweep3d[i + 1];
      if (aoaDeg >= a.aoa && aoaDeg <= b.aoa) {
        const t = (aoaDeg - a.aoa) / Math.max(1e-6, b.aoa - a.aoa);
        cl2dOp = a.cl2d + (b.cl2d - a.cl2d) * t;
        break;
      }
    }
    const finiteFactor = ar / (ar + (2 * Math.PI) / (Math.PI * oswald));
    const cl3dOp = cl2dOp * finiteFactor;

    const spanM = req.wingspan_m ?? 11.0;
    const chordM = spanM / ar;
    const wingAreaM2 = req.wingArea_m2 ?? spanM * chordM;
    const velMs = req.airspeed_kts ? req.airspeed_kts * ISA_CONSTANTS.KTS_TO_MS : 60;
    const fw = computeFiniteWingAerodynamics({
      wingspan_m: spanM,
      chord_m: chordM,
      wingArea_m2: wingAreaM2,
      oswaldEfficiency: oswald,
      cl: cl3dOp,
      velocity_ms: velMs,
      density_kg_m3: 1.225,
    });
    const cdTotal = cd0 + fw.cdi;
    const ldOp = cdTotal > 1e-4 ? cl3dOp / cdTotal : 0;
    const ldMaxTheory = Math.sqrt((Math.PI * oswald * ar) / (4 * cd0));

    return {
      module: 'lifting-line',
      liftingLineSweep3D: sweep3d,
      finiteWingComparison: {
        aspectRatio: Number(fw.aspectRatio.toFixed(2)),
        oswaldEfficiency: oswald,
        clAlpha_per_rad: Number((2 * Math.PI * finiteFactor).toFixed(4)),
        cl: Number(cl3dOp.toFixed(4)),
        cl2dOp,
        cl3dOp,
        finiteFactor,
        cdi: Number(fw.cdi.toFixed(5)),
        cdTotal,
        ldOp,
        ldMaxTheory,
        inducedAlpha_deg: Number(fw.inducedAlpha_deg.toFixed(3)),
        downwashAngle_deg: Number(fw.downwashAngle_deg.toFixed(3)),
        equivalentCirculation_m2_s: Number(fw.equivalentCirculation_m2_s.toFixed(2)),
        ellipticRootCirculation_m2_s: Number(fw.ellipticRootCirculation_m2_s.toFixed(2)),
        lift_N: fw.lift_N,
      },
    };
  }

  if (req.module === 'boundary-layer') {
    const selectedRe = Math.max(1e3, req.reynolds ?? 3_000_000);
    const xc = Math.max(0.01, Math.min(1.0, req.xc ?? 0.5));
    const localRe = Math.max(100, selectedRe * xc);
    const fp = computeFlatPlateSkinFriction(selectedRe, localRe);

    const reCurve: Array<{ logRe: number; lamMeanCf: number; turbMeanCf: number }> = [];
    for (let exp = 4.0; exp <= 8.001; exp += 0.2) {
      const r = Math.pow(10, exp);
      const cf = computeFlatPlateSkinFriction(r);
      reCurve.push({
        logRe: Number(exp.toFixed(2)),
        lamMeanCf: Number((cf.laminarMeanCf * 1000).toFixed(3)),
        turbMeanCf: Number((cf.turbulentMeanCf * 1000).toFixed(3)),
      });
    }

    const chordCurve: Array<{ xc: number; lamLocalCf: number; turbLocalCf: number }> = [];
    for (let i = 1; i <= 20; i++) {
      const xPos = i * 0.05;
      const cf = computeFlatPlateSkinFriction(selectedRe, Math.max(100, selectedRe * xPos));
      chordCurve.push({
        xc: Number(xPos.toFixed(2)),
        lamLocalCf: Number((cf.laminarLocalCf * 1000).toFixed(3)),
        turbLocalCf: Number((cf.turbulentLocalCf * 1000).toFixed(3)),
      });
    }

    return {
      module: 'boundary-layer',
      boundaryLayerEval: {
        laminarMeanCf: fp.laminarMeanCf,
        turbulentMeanCf: fp.turbulentMeanCf,
        laminarLocalCf: fp.laminarLocalCf,
        turbulentLocalCf: fp.turbulentLocalCf,
        turbulentWingCdf: fp.turbulentWingCdf,
        reCurve,
        chordCurve,
      },
    };
  }

  // Default: 'cp-stall' (pure 2D airfoil section analysis used in Learning Lab Module 2)
  const foilKey: 'naca0012' | 'naca2412' =
    req.foilId === 'naca0012' || req.modelType === 'naca0012' ? 'naca0012' : 'naca2412';
  const cfg = AIRCRAFT_MODELS[foilKey];
  const dataset = NACA_BENCHMARKS[foilKey];
  const aoaDeg = req.aoa_deg ?? 6.0;
  const mach = Math.max(0, Math.min(0.85, req.mach ?? 0.15));
  const reynolds = Math.max(1e4, req.reynolds ?? 3_000_000);

  const reynoldsShift = Math.max(-1.8, Math.min(1.8, Math.log10(Math.max(1e4, reynolds) / 3e6) * 0.85));
  const effStall = Math.max(4, cfg.stallAngle + reynoldsShift);
  const sep = computeSeparationOnset({
    aoaDeg,
    posStallAngle: cfg.stallAngle,
    negStallAngle: foilKey === 'naca0012' ? cfg.stallAngle : cfg.stallAngle * 0.8,
    reynolds,
  });

  const isStalled = Math.abs(aoaDeg) >= effStall;
  const degPastStall = isStalled ? Math.abs(aoaDeg) - effStall : 0;

  const beta = Math.sqrt(Math.max(0.2, 1 - Math.min(0.7, mach) ** 2));
  const slope2dPerDeg = ((2 * Math.PI) / beta) * (Math.PI / 180);
  const alphaZero = cfg.alphaZeroLift ?? 0;
  const linear2dCl = slope2dPerDeg * (aoaDeg - alphaZero);
  const cl2d =
    sep.xSeparationUpper >= 0.999
      ? Math.max(-cfg.clMax, Math.min(cfg.clMax, linear2dCl))
      : linear2dCl * sep.kirchhoffLiftFactor;

  const cp = computeChordwiseCpAndLift({
    targetCl: cl2d,
    aoaDeg,
    mach,
    reynolds,
    thicknessRatio: cfg.thicknessRatio ?? 0.12,
    camberRatio: cfg.camberRatio ?? 0,
    flapsDeg: 0,
    xSeparationUpper: sep.xSeparationUpper,
    isStalled,
    degPastStall,
  });

  const xfoilStations = getBenchmarkCpStations(dataset, aoaDeg);

  return {
    module: 'cp-stall',
    cpStations: cp.stations,
    cpStallEval: {
      effStall,
      isStalled,
      degPastStall,
      beta,
      cl2d,
      separationXc: cp.separationXc,
      xTransitionUpper: cp.xTransitionUpper,
      stagnationXc: cp.stagnationXc,
      clIntegrated: cp.clIntegrated,
      suctionPercentage: cp.suctionPercentage,
      kuttaTeDeltaCp: cp.kuttaTeDeltaCp,
      maxAdversePressureGrad: cp.maxAdversePressureGrad,
      boundaryLayerRegime: cp.boundaryLayerRegime,
      xfoilStations,
      benchmarkName: dataset.name,
      benchmarkReference: dataset.reference,
    },
  };
}
