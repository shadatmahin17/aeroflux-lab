import { describe, expect, it, vi } from 'vitest';
import { evaluateLbmDiagnostics } from '../../lib/lbm/lbmDiagnostics';
import { computeAirfoilAnnotations2D } from '../../lib/lbm/airfoilAnnotations2d';
import { lbmNaca4 } from '../../lib/lbm/tunnel2d.js';
import { runNeuroFoilPrediction } from '../../lib/neurofoil';

describe('Client 2D Aerodynamic Benchmarks, LBM Stability & Isolation', () => {
  it('flags D2Q9 LBM incompressible Mach limit and BGK tau0 stability violations locally', () => {
    const unstable = evaluateLbmDiagnostics({ u0: 0.2, tau0: 0.502, nx: 640, ny: 320 });
    expect(unstable.machValid).toBe(false);
    expect(unstable.bgkStable).toBe(false);
    expect(unstable.validationStatus).toBe('failed');
    expect(unstable.warnings.length).toBeGreaterThanOrEqual(2);

    const stable = evaluateLbmDiagnostics({ u0: 0.06, tau0: 0.56, nx: 640, ny: 320 });
    expect(stable.machValid).toBe(true);
    expect(stable.bgkStable).toBe(true);
  });

  it('computes 2D airfoil stagnation, transition, and separation annotations strictly client-side with zero network calls', () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    const coords = lbmNaca4(2, 4, 12, 40) as Array<[number, number]>;
    const attached = computeAirfoilAnnotations2D({
      coords,
      alphaDeg: 5,
      u0Scaled: 35,
      cl: 0.65,
      separationPct: 0,
      camberHint: 0.02,
    });
    expect(attached.stagnationXc).toBeGreaterThanOrEqual(0);
    expect(attached.stagnationXc).toBeLessThanOrEqual(0.15);
    expect(attached.xTransitionUpper).toBeGreaterThan(0);
    expect(attached.xTransitionUpper).toBeLessThan(1);
    expect(attached.xSeparationUpper).toBeGreaterThan(0.8);

    const stalled = computeAirfoilAnnotations2D({
      coords,
      alphaDeg: 18,
      u0Scaled: 35,
      cl: 0.9,
      separationPct: 55,
      camberHint: 0.02,
    });
    expect(stalled.xSeparationUpper).toBeLessThan(attached.xSeparationUpper);
    expect(fetchSpy).not.toHaveBeenCalled();
    fetchSpy.mockRestore();
  });

  it('generates NACA 4-digit geometry and evaluates 2D NeuroFoil polar strictly in-browser', () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    const coords = lbmNaca4(2, 4, 12, 40) as Array<[number, number]>;
    expect(coords.length).toBeGreaterThan(60);

    const pred = runNeuroFoilPrediction('NACA 2412', coords, 3_000_000);
    expect(pred.polar.length).toBeGreaterThan(5);
    expect(pred.maxCl).toBeGreaterThan(0.8);
    expect(fetchSpy).not.toHaveBeenCalled();
    fetchSpy.mockRestore();
  });
});
