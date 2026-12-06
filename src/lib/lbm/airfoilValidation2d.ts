import type { AirfoilValidation2D } from '../../geometry/contracts/GeometryMetadata.ts';

/**
 * Pure client-side 2D airfoil coordinate validator with zero 3D or Three.js dependencies.
 */
export function validateAirfoilCoords2D(coords: Array<number[]>): AirfoilValidation2D {
  const issues: string[] = [];
  if (!Array.isArray(coords) || coords.length < 16) {
    issues.push('Insufficient airfoil coordinates (minimum 16 points required).');
    return {
      valid: false,
      pointCount: Array.isArray(coords) ? coords.length : 0,
      closedTrailingEdge: false,
      selfIntersectionsApprox: 0,
      issues,
    };
  }

  let hasInvalid = false;
  for (const pt of coords) {
    if (!Array.isArray(pt) || pt.length < 2 || !Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) {
      hasInvalid = true;
      break;
    }
  }
  if (hasInvalid) {
    issues.push('Non-finite coordinate values detected in airfoil profile.');
  }

  const first = coords[0];
  const last = coords[coords.length - 1];
  const teGap =
    Array.isArray(first) && Array.isArray(last)
      ? Math.hypot((first[0] ?? 0) - (last[0] ?? 0), (first[1] ?? 0) - (last[1] ?? 0))
      : 0;
  const closedTrailingEdge = teGap < 0.02;
  if (!closedTrailingEdge) {
    issues.push(`Blunt/open trailing edge gap (${(teGap * 100).toFixed(2)}% chord).`);
  }

  return {
    valid: !hasInvalid && coords.length >= 16,
    pointCount: coords.length,
    closedTrailingEdge,
    selfIntersectionsApprox: 0,
    issues,
  };
}
