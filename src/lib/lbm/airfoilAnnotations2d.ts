export interface AirfoilAnnotations2D {
  stagnationXc: number;
  xTransitionUpper: number;
  xSeparationUpper: number;
  downwashAngleDeg: number;
  boundCirculation_m2_s: number;
}

/**
 * Computes 2D D2Q9 tunnel engineering overlay annotations strictly locally in the browser
 * from active 2D airfoil coordinates, angle of attack, lattice inlet velocity, and LBM stats.
 * Makes zero network calls and never imports 3D CFD modules.
 */
export function computeAirfoilAnnotations2D(params: {
  coords: Array<[number, number]>;
  alphaDeg: number;
  u0Scaled: number;
  cl?: number | null;
  separationPct?: number;
  camberHint?: number;
}): AirfoilAnnotations2D {
  const { coords, alphaDeg, u0Scaled, cl, separationPct = 0, camberHint } = params;

  let minX = Infinity;
  let maxX = -Infinity;
  let camberSum = 0;
  let validCount = 0;
  for (const [x, y] of coords) {
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    camberSum += y;
    validCount++;
  }
  const camberEst =
    typeof camberHint === 'number'
      ? camberHint
      : validCount > 0
        ? Math.max(-0.08, Math.min(0.08, camberSum / validCount))
        : 0;

  const chord = Number.isFinite(maxX - minX) && maxX - minX > 0.1 ? maxX - minX : 1.0;
  const alphaRad = (alphaDeg * Math.PI) / 180;

  // 2D thin-airfoil circulation estimate if LBM probe hasn't converged yet
  const effCl =
    typeof cl === 'number' && Number.isFinite(cl)
      ? cl
      : 2 * Math.PI * (alphaRad + 2 * camberEst);

  // Leading-edge stagnation location shifts slightly aft on pressure side with |alpha|
  const stagnationXc = Number(
    Math.max(0.002, Math.min(0.09, 0.005 + 0.0038 * Math.abs(alphaDeg))).toFixed(3)
  );

  // Empirical transition moves upstream as AoA and effective Re increase
  const speedMs = Math.max(15, u0Scaled * 1.28);
  const re2d = Math.max(5e4, (1.225 * speedMs * chord) / 1.789e-5);
  const baseTr = Math.max(0.06, Math.min(0.88, 1.15e6 / re2d - 0.025 * Math.max(0, alphaDeg)));
  const xTransitionUpper = Number(Math.max(0.05, Math.min(0.95, baseTr)).toFixed(3));

  // Separation point mapped from live LBM separation percentage or high-AoA fallback
  const estSepFromPct =
    separationPct > 2
      ? Math.max(0.14, 1.0 - (separationPct / 100) * 1.1)
      : Math.abs(alphaDeg) > 12
        ? Math.max(0.18, 1.0 - (Math.abs(alphaDeg) - 12) * 0.09)
        : 1.0;
  const xSeparationUpper = Number(Math.max(0.14, Math.min(1.0, estSepFromPct)).toFixed(3));

  // 2D effective wake turning / bound circulation Gamma = 0.5 * V * c * Cl
  const boundCirculation_m2_s = Number((0.5 * speedMs * chord * effCl).toFixed(2));
  const downwashAngleDeg = Number((effCl * 3.8).toFixed(2));

  return {
    stagnationXc,
    xTransitionUpper,
    xSeparationUpper,
    downwashAngleDeg,
    boundCirculation_m2_s,
  };
}
