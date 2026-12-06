import { describe, expect, it } from 'vitest';
import {
  buildAeroResultFromForces,
  buildAircraftGeometryContract,
  deriveFlowConditions,
} from '../../simulation/contracts/ScientificContracts';
import { AIRCRAFT_MODELS } from '../../shared/aircraftCatalog';
import {
  packFlowField3DBinary,
  packHeatmapRequestBinary,
  unpackFlowField3DBinary,
  unpackHeatmapColorsBinary,
  unpackHeatmapRequestBinary,
  packHeatmapColorsBinary,
} from '../../shared/cfdContracts';
import { lbmNaca4 } from '../../lib/lbm/tunnel2d.js';

describe('Level 2: Client Contracts, Binary Codecs & 2D Symmetry', () => {
  it('derives single-source-of-truth FlowConditions and Lifting-Line AeroResult identities', () => {
    const cfg = AIRCRAFT_MODELS.validation_wing;
    const geom = buildAircraftGeometryContract(cfg);
    expect(geom.aspectRatio).toBeCloseTo(6.0, 4);

    const flow = deriveFlowConditions({
      altitude_m: 3000,
      velocity_ms: 150,
      chord_m: cfg.chord,
      angleOfAttackDeg: 5,
    });
    expect(flow.reynolds).toBeCloseTo((flow.density * flow.velocity * flow.chord) / flow.dynamicViscosity, 6);
    expect(flow.mach).toBeCloseTo(flow.velocity / flow.speedOfSound, 8);
    expect(flow.dynamicPressure).toBeCloseTo(0.5 * flow.density * flow.velocity * flow.velocity, 6);

    const result = buildAeroResultFromForces({
      geometry: geom,
      flow,
      cl: 0.55,
      cd0: 0.012,
      cdSep: 0.002,
      cdWave: 0.0,
      isStalled: false,
      stallMarginDeg: 10,
      flowState: 'Attached Turbulent',
    });
    expect(result.cdi).toBeCloseTo((0.55 * 0.55) / (Math.PI * geom.aspectRatio * geom.oswaldEfficiency), 8);
    expect(result.dragCoefficient).toBeCloseTo(0.012 + result.cdi + 0.002, 8);
    expect(result.downwashAngleDeg).toBeCloseTo(2 * result.inducedAlphaDeg, 8);
  });

  it('produces symmetric upper/lower surface coordinates for 2D NACA 0012 geometry', () => {
    const coords = lbmNaca4(0, 0, 12, 40) as Array<[number, number]>;
    expect(coords.length).toBeGreaterThan(60);
    const maxY = Math.max(...coords.map(([, y]) => y));
    const minY = Math.min(...coords.map(([, y]) => y));
    expect(maxY).toBeGreaterThan(0.05);
    expect(minY).toBeCloseTo(-maxY, 3);
  });

  it('round-trips AF3D flow-field and AFHM/AFHC heatmap binary buffers losslessly', () => {
    const gridData = new Float32Array(7 * 2 * 2 * 2);
    gridData.set([1.1, 0.2, -0.1, 1.12, -0.35, 0.05, 0], 0);
    gridData.set([0.9, -0.1, 0.05, 0.91, 0.18, 0.02, 1], 7);

    const meta = {
      solverModel: 'Reduced-Order Test',
      vInf: 1.0,
      noseX: -1.0,
      halfSpan: 5.0,
      isUnsteady: false,
      emitterFrame: {
        xSpawn: -9,
        xRecycle: 12,
        yMid: 0,
        yHalf: 2,
        zHalf: 6,
        halfLength: 1,
        modelHeight: 0.2,
        modelSpan: 10,
        chordRef: 1.67,
        dsMax: 0.05,
      },
      modelBounds: {
        center: { x: 0, y: 0, z: 0 },
        minX: -1,
        maxX: 1,
        halfY: 0.2,
        halfZ: 5,
        lengthX: 2,
      },
      flowProfile: {
        archetype: 'extruded_2d_wing' as const,
        label: 'Extruded 2D Wing',
        detail: 'Uniform spanwise wing test fixture',
        halfSpan: 5,
        meanChord: 1.67,
        aspectRatio: 6,
        taperRatio: 1,
        thicknessRatio: 0.12,
        vortexCoreScale: 0.5,
        boundaryLayerScale: 0.6,
        centerRakeShare: 0.3,
        upwashPrecompY: -0.05,
        wingVerticalSpan: 1.8,
        centerVerticalSpan: 1.6,
        pivInnerYFrac: 0.2,
        pivOuterYFrac: 0.7,
        pivInnerZFrac: 0.4,
        xSpawn: -9,
        xRecycle: 12,
      },
      streamlines: [
        {
          role: 'wing' as const,
          points: [
            { x: -9, y: 0.2, z: 1, speed: 1, pressureCoeff: 0, pressureCoeffClamped: 0, vorticity: 0, isSeparated: false },
            { x: 0, y: 0.25, z: 1, speed: 1.1, pressureCoeff: -0.2, pressureCoeffClamped: -0.2, vorticity: 0.1, isSeparated: false },
          ],
        },
      ],
      quiverVectors: [{ x: 0, y: 0.3, z: 1, u: 1, v: 0, w: 0, speed: 1.1 }],
      gridHeader: {
        nx: 2,
        ny: 2,
        nz: 2,
        minX: -9,
        maxX: 12,
        minY: -2,
        maxY: 2,
        minZ: -6,
        maxZ: 6,
        aoaDeg: 5,
        vInf: 1.0,
      },
    };

    const packed = packFlowField3DBinary(meta, gridData);
    const unpacked = unpackFlowField3DBinary(packed);
    expect(unpacked.meta.solverModel).toBe('Reduced-Order Test');
    expect(unpacked.meta.streamlines.length).toBe(1);
    expect(unpacked.grid.data[0]).toBeCloseTo(1.1, 5);
    expect(unpacked.grid.data[13]).toBe(1);

    const hmMeta = {
      modelType: 'f22' as const,
      aoaDeg: 5,
      mach: 0.55,
      airspeed_kts: 350,
      altitude_ft: 10000,
      flapsDeg: 0,
      cl: 0.45,
      cd: 0.03,
      isStalled: false,
      vertexCount: 2,
    };
    const pos = new Float32Array([0, 0, 0, 1, 0.5, 0]);
    const norm = new Float32Array([0, 1, 0, 0, 1, 0]);
    const hmReq = packHeatmapRequestBinary(hmMeta, pos, norm);
    const hmReqUnpacked = unpackHeatmapRequestBinary(hmReq);
    expect(hmReqUnpacked.meta.modelType).toBe('f22');
    expect(hmReqUnpacked.positions[3]).toBeCloseTo(1, 5);

    const colors = new Float32Array([0.1, 0.5, 0.9, 0.9, 0.2, 0.1]);
    const hmResp = packHeatmapColorsBinary(colors);
    const hmColors = unpackHeatmapColorsBinary(hmResp);
    expect(hmColors.length).toBe(6);
    expect(hmColors[2]).toBeCloseTo(0.9, 5);
  });
});
