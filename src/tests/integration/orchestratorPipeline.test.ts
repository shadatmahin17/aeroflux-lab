import { describe, expect, it, vi } from 'vitest';
import { SimulationManager } from '../../simulation/core/SimulationManager';
import { LocalSimulationRepository } from '../../data/repositories/SimulationRepository';
import { lbmNaca4 } from '../../lib/lbm/tunnel2d.js';
import type {
  LbmDiagnosticsReport,
  NeuroFoilSurrogateOutput,
} from '../../simulation/contracts/SimulationOutput';

describe('Level 3: Client 2D Orchestrator, Caching & Zero-Network Isolation Integration', () => {
  it('runs 2D LBM Diagnostics and NeuroFoil engines locally through SimulationManager with zero network requests and deterministic caching', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    const manager = new SimulationManager();
    const repo = new LocalSimulationRepository();
    manager.setRepository(repo);

    const coords = lbmNaca4(0, 4, 12, 40) as Array<[number, number]>;
    const lbmDiag1 = await manager.execute<
      { airfoilName: string; coords: Array<[number, number]>; alphaDeg: number; u0: number },
      LbmDiagnosticsReport
    >(
      'lbm-2d',
      {
        airfoilName: 'NACA 0012',
        coords,
        alphaDeg: 6,
        u0: 0.06,
      },
      {
        projectId: 'test-2d-suite',
        persistRecord: true,
        modelName: 'NACA 0012 2D',
      }
    );
    expect(lbmDiag1.fromCache).toBe(false);
    expect(lbmDiag1.result.machValid).toBe(true);
    expect(lbmDiag1.result.bgkStable).toBe(true);
    expect(lbmDiag1.result.solidCellCount).toBeGreaterThan(200);
    expect(lbmDiag1.metadata.inputHash).toMatch(/^[0-9a-f]{16}$/);

    const lbmDiagCached = await manager.execute<
      { airfoilName: string; coords: Array<[number, number]>; alphaDeg: number; u0: number },
      LbmDiagnosticsReport
    >(
      'lbm-2d',
      {
        airfoilName: 'NACA 0012',
        coords,
        alphaDeg: 6,
        u0: 0.06,
      },
      { projectId: 'test-2d-suite' }
    );
    expect(lbmDiagCached.fromCache).toBe(true);
    expect(lbmDiagCached.metadata.inputHash).toBe(lbmDiag1.metadata.inputHash);

    const saved = await repo.getById(lbmDiag1.runId);
    expect(saved).not.toBeNull();
    expect(saved!.metadata.inputHash).toBe(lbmDiag1.metadata.inputHash);

    const neuro = await manager.execute<
      { airfoilName: string; coords: Array<[number, number]>; reynolds: number },
      NeuroFoilSurrogateOutput
    >('neurofoil', {
      airfoilName: 'NACA 0012',
      coords,
      reynolds: 3_000_000,
    });
    expect(neuro.result.valid).toBe(true);
    expect(neuro.result.prediction.polar.length).toBeGreaterThan(5);

    expect(fetchSpy).not.toHaveBeenCalled();
    fetchSpy.mockRestore();
  });
});
