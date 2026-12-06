import type { Lbm2DInput, SimulationRequest } from '../simulation/contracts/SimulationInput';
import type { LbmDiagnosticsReport } from '../simulation/contracts/SimulationOutput';
import { evaluateLbmDiagnostics, rasterizeLbmSolidMask } from '../lib/lbm/lbmDiagnostics';

export interface WorkerHandlerResult<T> {
  result: T;
  transferables?: Transferable[];
}

export function runLbmDiagnosticsTask(
  input: Lbm2DInput,
  onProgress?: (progress: number, stage?: string) => void
): WorkerHandlerResult<LbmDiagnosticsReport> {
  onProgress?.(0.35, 'Rasterizing airfoil solid mask');
  const { mask, solidCellCount } = rasterizeLbmSolidMask(
    input.coords,
    input.alphaDeg,
    input.nx,
    input.ny
  );
  onProgress?.(0.75, 'Checking Mach & BGK relaxation stability');
  const diag = evaluateLbmDiagnostics({
    u0: input.u0,
    tau0: input.tau0,
    nx: input.nx,
    ny: input.ny,
    observedCl: input.observedCl,
    observedCd: input.observedCd,
    residualDelta: input.residualDelta,
    solidCellCount,
  });
  onProgress?.(1.0, 'Complete');
  return {
    result: {
      ...diag,
      solidMask: mask,
    },
    transferables: [mask.buffer],
  };
}

export async function dispatchWorkerRequest(
  req: SimulationRequest,
  onProgress?: (progress: number, stage?: string) => void
): Promise<WorkerHandlerResult<unknown>> {
  switch (req.type) {
    case 'RUN_LBM_DIAGNOSTICS':
      return runLbmDiagnosticsTask(req.input, onProgress);
    default:
      throw new Error(`Unsupported client worker task "${req.type}": 3D tasks execute on the backend API.`);
  }
}
