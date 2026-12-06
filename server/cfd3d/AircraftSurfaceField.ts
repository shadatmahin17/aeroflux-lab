import type { Aircraft3DMeshData } from './aircraft3DGeometry.ts';

export interface SpanSectionInfo {
  leX: number;
  teX: number;
  quarterChordX: number;
  chord: number;
  yMid: number;
  thickness: number;
}

export interface SurfaceSample {
  dist: number;
  nx: number;
  ny: number;
  nz: number;
  inside: boolean;
}

export interface SurfaceFlowMetrics {
  minChord: number;
  maxChord: number;
  meanChord: number;
  taperRatio: number;
  centerChord: number;
  outboardChord: number;
  centerThickness: number;
  wingMeanThickness: number;
  fuselageToWingRatio: number;
  minWingYMid: number;
  maxWingYMid: number;
  activeSliceCount: number;
  effectiveSpanRatio: number;
}

export class AircraftSurfaceField {
  public readonly minX: number;
  public readonly maxX: number;
  public readonly minY: number;
  public readonly maxY: number;
  public readonly minZ: number;
  public readonly maxZ: number;
  public readonly halfSpan: number;
  public readonly halfLength: number;
  public readonly height: number;
  public readonly meanChord: number;
  public readonly cellSize: number;
  public readonly dMin: number;

  private readonly nx = 84;
  private readonly ny = 48;
  private readonly nz = 84;

  private readonly padMinX: number;
  private readonly padMinY: number;
  private readonly padMinZ: number;
  private readonly padMaxX: number;
  private readonly padMaxY: number;
  private readonly padMaxZ: number;
  private readonly dx: number;
  private readonly dy: number;
  private readonly dz: number;
  private readonly invDx: number;
  private readonly invDy: number;
  private readonly invDz: number;

  private readonly sdfGrid: Float32Array;

  private readonly spanSlices = 32;
  private readonly sliceLeX: Float32Array;
  private readonly sliceTeX: Float32Array;
  private readonly sliceYMid: Float32Array;
  private readonly sliceThick: Float32Array;
  private readonly sliceHasGeo: Uint8Array;

  private constructor(
    points: Float32Array,
    pointCount: number,
    bounds: { minX: number; maxX: number; minY: number; maxY: number; minZ: number; maxZ: number }
  ) {
    this.minX = bounds.minX;
    this.maxX = bounds.maxX;
    this.minY = bounds.minY;
    this.maxY = bounds.maxY;
    this.minZ = bounds.minZ;
    this.maxZ = bounds.maxZ;
    this.halfSpan = Math.max(1.0, Math.abs(bounds.minZ), Math.abs(bounds.maxZ));

    const rawSizeX = Math.max(0.5, bounds.maxX - bounds.minX);
    const rawSizeY = Math.max(0.25, bounds.maxY - bounds.minY);
    const rawSizeZ = Math.max(0.5, bounds.maxZ - bounds.minZ);
    this.halfLength = 0.5 * rawSizeX;
    this.height = rawSizeY;

    const padX = Math.max(0.25, 0.175 * rawSizeX);
    const padY = Math.max(0.45, 0.175 * rawSizeY);
    const padZ = Math.max(0.25, 0.175 * rawSizeZ);
    this.padMinX = bounds.minX - padX;
    this.padMinY = bounds.minY - padY;
    this.padMinZ = bounds.minZ - padZ;
    this.padMaxX = bounds.maxX + padX;
    this.padMaxY = bounds.maxY + padY;
    this.padMaxZ = bounds.maxZ + padZ;

    const sizeX = Math.max(1.0, this.padMaxX - this.padMinX);
    const sizeY = Math.max(0.9, this.padMaxY - this.padMinY);
    const sizeZ = Math.max(1.0, this.padMaxZ - this.padMinZ);

    this.dx = sizeX / (this.nx - 1);
    this.dy = sizeY / (this.ny - 1);
    this.dz = sizeZ / (this.nz - 1);
    this.cellSize = Math.max(this.dx, this.dy, this.dz);
    this.dMin = 2.0 * this.cellSize;
    this.invDx = (this.nx - 1) / sizeX;
    this.invDy = (this.ny - 1) / sizeY;
    this.invDz = (this.nz - 1) / sizeZ;

    const nx = this.nx;
    const ny = this.ny;
    const nz = this.nz;
    const total = nx * ny * nz;

    const distGrid = new Float32Array(total);
    const surfX = new Float32Array(total);
    const surfY = new Float32Array(total);
    const surfZ = new Float32Array(total);
    distGrid.fill(1e6);

    this.sdfGrid = new Float32Array(total);

    this.sliceLeX = new Float32Array(this.spanSlices);
    this.sliceTeX = new Float32Array(this.spanSlices);
    this.sliceYMid = new Float32Array(this.spanSlices);
    this.sliceThick = new Float32Array(this.spanSlices);
    this.sliceHasGeo = new Uint8Array(this.spanSlices);

    const sliceMinY = new Float32Array(this.spanSlices).fill(1e6);
    const sliceMaxY = new Float32Array(this.spanSlices).fill(-1e6);
    const sliceYSum = new Float64Array(this.spanSlices);
    const sliceY2Sum = new Float64Array(this.spanSlices);
    const sliceYCount = new Uint32Array(this.spanSlices);
    this.sliceLeX.fill(1e6);
    this.sliceTeX.fill(-1e6);

    for (let i = 0; i < pointCount; i++) {
      const px = points[i * 3];
      const py = points[i * 3 + 1];
      const pz = points[i * 3 + 2];

      const sNorm = (pz + this.halfSpan) / (2 * this.halfSpan);
      const sIdx = Math.max(0, Math.min(this.spanSlices - 1, Math.floor(sNorm * this.spanSlices)));
      this.sliceHasGeo[sIdx] = 1;
      if (px < this.sliceLeX[sIdx]) this.sliceLeX[sIdx] = px;
      if (px > this.sliceTeX[sIdx]) this.sliceTeX[sIdx] = px;
      if (py < sliceMinY[sIdx]) sliceMinY[sIdx] = py;
      if (py > sliceMaxY[sIdx]) sliceMaxY[sIdx] = py;
      sliceYSum[sIdx] += py;
      sliceY2Sum[sIdx] += py * py;
      sliceYCount[sIdx]++;

      const gx0 = Math.floor((px - this.padMinX) * this.invDx);
      const gy0 = Math.floor((py - this.padMinY) * this.invDy);
      const gz0 = Math.floor((pz - this.padMinZ) * this.invDz);

      for (let oz = 0; oz <= 1; oz++) {
        const gz = gz0 + oz;
        if (gz < 0 || gz >= nz) continue;
        const cz = this.padMinZ + gz * this.dz;
        for (let oy = 0; oy <= 1; oy++) {
          const gy = gy0 + oy;
          if (gy < 0 || gy >= ny) continue;
          const cy = this.padMinY + gy * this.dy;
          for (let ox = 0; ox <= 1; ox++) {
            const gx = gx0 + ox;
            if (gx < 0 || gx >= nx) continue;
            const cx = this.padMinX + gx * this.dx;
            const d = Math.hypot(cx - px, cy - py, cz - pz);
            const idx = (gz * ny + gy) * nx + gx;
            if (d < distGrid[idx]) {
              distGrid[idx] = d;
              surfX[idx] = px;
              surfY[idx] = py;
              surfZ[idx] = pz;
            }
          }
        }
      }
    }

    let chordSum = 0;
    let chordCount = 0;
    for (let s = 0; s < this.spanSlices; s++) {
      if (this.sliceHasGeo[s] && sliceYCount[s] > 0) {
        const meanY = sliceYSum[s] / sliceYCount[s];
        const varianceY = Math.max(0, sliceY2Sum[s] / sliceYCount[s] - meanY * meanY);
        const rmsSpanThick = 2.8 * Math.sqrt(varianceY);
        const fullThick = sliceMaxY[s] - sliceMinY[s];
        this.sliceYMid[s] = meanY;
        this.sliceThick[s] = Math.max(0.18, Math.min(fullThick, Math.max(0.18, rmsSpanThick)));
        const c = Math.max(0.5, this.sliceTeX[s] - this.sliceLeX[s]);
        chordSum += c;
        chordCount++;
      } else {
        this.sliceLeX[s] = bounds.minX * 0.4;
        this.sliceTeX[s] = bounds.maxX * 0.6;
        this.sliceYMid[s] = 0;
        this.sliceThick[s] = 0.25;
      }
    }
    this.meanChord = chordCount > 0 ? chordSum / chordCount : Math.max(2.0, (bounds.maxX - bounds.minX) * 0.55);

    const propagate = (gx: number, gy: number, gz: number, ox: number, oy: number, oz: number) => {
      const nxIdx = gx + ox;
      const nyIdx = gy + oy;
      const nzIdx = gz + oz;
      if (nxIdx < 0 || nxIdx >= nx || nyIdx < 0 || nyIdx >= ny || nzIdx < 0 || nzIdx >= nz) return;

      const dstIdx = (gz * ny + gy) * nx + gx;
      const srcIdx = (nzIdx * ny + nyIdx) * nx + nxIdx;
      if (distGrid[srcIdx] > 1e5) return;

      const sx = surfX[srcIdx];
      const sy = surfY[srcIdx];
      const sz = surfZ[srcIdx];
      const cx = this.padMinX + gx * this.dx;
      const cy = this.padMinY + gy * this.dy;
      const cz = this.padMinZ + gz * this.dz;
      const d = Math.hypot(cx - sx, cy - sy, cz - sz);

      if (d < distGrid[dstIdx]) {
        distGrid[dstIdx] = d;
        surfX[dstIdx] = sx;
        surfY[dstIdx] = sy;
        surfZ[dstIdx] = sz;
      }
    };

    for (let gz = 0; gz < nz; gz++) {
      for (let gy = 0; gy < ny; gy++) {
        for (let gx = 0; gx < nx; gx++) {
          propagate(gx, gy, gz, -1, 0, 0);
          propagate(gx, gy, gz, 0, -1, 0);
          propagate(gx, gy, gz, 0, 0, -1);
          propagate(gx, gy, gz, -1, -1, 0);
          propagate(gx, gy, gz, -1, 0, -1);
          propagate(gx, gy, gz, 0, -1, -1);
          propagate(gx, gy, gz, -1, 1, 0);
          propagate(gx, gy, gz, -1, 0, 1);
          propagate(gx, gy, gz, 0, -1, 1);
          propagate(gx, gy, gz, -1, -1, -1);
        }
      }
    }

    for (let gz = nz - 1; gz >= 0; gz--) {
      for (let gy = ny - 1; gy >= 0; gy--) {
        for (let gx = nx - 1; gx >= 0; gx--) {
          propagate(gx, gy, gz, 1, 0, 0);
          propagate(gx, gy, gz, 0, 1, 0);
          propagate(gx, gy, gz, 0, 0, 1);
          propagate(gx, gy, gz, 1, 1, 0);
          propagate(gx, gy, gz, 1, 0, 1);
          propagate(gx, gy, gz, 0, 1, 1);
          propagate(gx, gy, gz, 1, -1, 0);
          propagate(gx, gy, gz, 1, 0, -1);
          propagate(gx, gy, gz, 0, 1, -1);
          propagate(gx, gy, gz, 1, 1, 1);
        }
      }
    }

    const shellThresh = Math.max(
      0.85 * Math.max(this.dx, this.dy, this.dz),
      0.58 * Math.hypot(this.dx, this.dy, this.dz)
    );
    const shell = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      if (distGrid[i] <= shellThresh) {
        shell[i] = 1;
      }
    }

    const exterior = new Uint8Array(total);
    const queue = new Int32Array(total);
    let qHead = 0;
    let qTail = 0;

    const enqueue = (idx: number) => {
      if (!exterior[idx] && !shell[idx]) {
        exterior[idx] = 1;
        queue[qTail++] = idx;
      }
    };

    for (let gz = 0; gz < nz; gz++) {
      for (let gy = 0; gy < ny; gy++) {
        enqueue((gz * ny + gy) * nx);
        enqueue((gz * ny + gy) * nx + (nx - 1));
      }
    }
    for (let gz = 0; gz < nz; gz++) {
      for (let gx = 0; gx < nx; gx++) {
        enqueue(gz * ny * nx + gx);
        enqueue((gz * ny + (ny - 1)) * nx + gx);
      }
    }
    for (let gy = 0; gy < ny; gy++) {
      for (let gx = 0; gx < nx; gx++) {
        enqueue(gy * nx + gx);
        enqueue(((nz - 1) * ny + gy) * nx + gx);
      }
    }

    const strideZ = nx * ny;
    while (qHead < qTail) {
      const idx = queue[qHead++];
      const gz = Math.floor(idx / strideZ);
      const rem = idx - gz * strideZ;
      const gy = Math.floor(rem / nx);
      const gx = rem - gy * nx;

      if (gx > 0) enqueue(idx - 1);
      if (gx < nx - 1) enqueue(idx + 1);
      if (gy > 0) enqueue(idx - nx);
      if (gy < ny - 1) enqueue(idx + nx);
      if (gz > 0) enqueue(idx - strideZ);
      if (gz < nz - 1) enqueue(idx + strideZ);
    }

    const solid = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      if (!exterior[i]) {
        solid[i] = 1;
      }
    }

    const rawSdf = new Float32Array(total);
    for (let i = 0; i < total; i++) {
      rawSdf[i] = solid[i] ? -Math.max(distGrid[i], 0.05) : distGrid[i];
    }

    this.sdfGrid.set(rawSdf);
    for (let gz = 1; gz < nz - 1; gz++) {
      for (let gy = 1; gy < ny - 1; gy++) {
        for (let gx = 1; gx < nx - 1; gx++) {
          const cIdx = (gz * ny + gy) * nx + gx;
          const sum =
            rawSdf[cIdx] * 4 +
            rawSdf[cIdx - 1] +
            rawSdf[cIdx + 1] +
            rawSdf[cIdx - nx] +
            rawSdf[cIdx + nx] +
            rawSdf[cIdx - strideZ] +
            rawSdf[cIdx + strideZ];
          const avg = sum / 10;
          this.sdfGrid[cIdx] = solid[cIdx] ? Math.min(-0.04, avg) : avg;
        }
      }
    }
  }

  private static sampleTriangle(
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cx: number, cy: number, cz: number,
    targetStep: number,
    pushPt: (x: number, y: number, z: number) => void
  ): void {
    const eAB = Math.hypot(bx - ax, by - ay, bz - az);
    const eBC = Math.hypot(cx - bx, cy - by, cz - bz);
    const eCA = Math.hypot(ax - cx, ay - cy, az - cz);
    const maxEdge = Math.max(eAB, eBC, eCA);

    if (maxEdge <= targetStep) {
      pushPt((ax + bx + cx) / 3, (ay + by + cy) / 3, (az + bz + cz) / 3);
      return;
    }

    let p0x = ax, p0y = ay, p0z = az;
    let p1x = bx, p1y = by, p1z = bz;
    let p2x = cx, p2y = cy, p2z = cz;
    let shortLen = eBC;
    let longLen = Math.max(eAB, eCA);

    if (eAB <= eBC && eAB <= eCA) {
      p0x = cx; p0y = cy; p0z = cz;
      p1x = ax; p1y = ay; p1z = az;
      p2x = bx; p2y = by; p2z = bz;
      shortLen = eAB;
      longLen = Math.max(eCA, eBC);
    } else if (eCA <= eAB && eCA <= eBC) {
      p0x = bx; p0y = by; p0z = bz;
      p1x = cx; p1y = cy; p1z = cz;
      p2x = ax; p2y = ay; p2z = az;
      shortLen = eCA;
      longLen = Math.max(eAB, eBC);
    }

    const rows = Math.min(128, Math.max(2, Math.ceil(longLen / targetStep)));
    for (let r = 0; r <= rows; r++) {
      const t = r / rows;
      const lx = p0x + (p1x - p0x) * t;
      const ly = p0y + (p1y - p0y) * t;
      const lz = p0z + (p1z - p0z) * t;

      const rx = p0x + (p2x - p0x) * t;
      const ry = p0y + (p2y - p0y) * t;
      const rz = p0z + (p2z - p0z) * t;

      const spanWidth = t * shortLen;
      const cols = r === 0 ? 0 : Math.min(48, Math.max(1, Math.ceil(spanWidth / targetStep)));
      if (cols === 0) {
        pushPt(lx, ly, lz);
      } else {
        for (let c = 0; c <= cols; c++) {
          const s = c / cols;
          pushPt(
            lx + (rx - lx) * s,
            ly + (ry - ly) * s,
            lz + (rz - lz) * s
          );
        }
      }
    }
  }

  private static estimateTriangleSamples(
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cx: number, cy: number, cz: number,
    targetStep: number
  ): number {
    const eAB = Math.hypot(bx - ax, by - ay, bz - az);
    const eBC = Math.hypot(cx - bx, cy - by, cz - bz);
    const eCA = Math.hypot(ax - cx, ay - cy, az - cz);
    const maxEdge = Math.max(eAB, eBC, eCA);
    if (maxEdge <= targetStep) return 1;

    let shortLen = eBC;
    let longLen = Math.max(eAB, eCA);
    if (eAB <= eBC && eAB <= eCA) {
      shortLen = eAB;
      longLen = Math.max(eCA, eBC);
    } else if (eCA <= eAB && eCA <= eBC) {
      shortLen = eCA;
      longLen = Math.max(eAB, eBC);
    }

    const rows = Math.min(128, Math.max(2, Math.ceil(longLen / targetStep)));
    const maxCols = Math.min(48, Math.max(1, Math.ceil(shortLen / targetStep)));
    return Math.ceil((rows + 1) * (0.5 * maxCols + 1));
  }

  public static fromRawTriangles(
    positions: Float32Array,
    indices?: Uint32Array | null
  ): AircraftSurfaceField | null {
    const vertCount = Math.floor(positions.length / 3);
    if (vertCount === 0) return null;

    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;
    let minZ = Infinity, maxZ = -Infinity;

    const vertStride = Math.max(1, Math.floor(vertCount / 65000));
    const step = vertCount <= 64 ? 1 : vertStride;
    for (let i = 0; i < vertCount; i += step) {
      const x = positions[i * 3];
      const y = positions[i * 3 + 1];
      const z = positions[i * 3 + 2];
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }

    if (!Number.isFinite(minX)) return null;

    const rawSizeX = Math.max(0.5, maxX - minX);
    const rawSizeY = Math.max(0.25, maxY - minY);
    const rawSizeZ = Math.max(0.5, maxZ - minZ);
    const estDx = (rawSizeX + 2 * Math.max(0.25, 0.175 * rawSizeX)) / 83;
    const estDy = (rawSizeY + 2 * Math.max(0.45, 0.175 * rawSizeY)) / 47;
    const estDz = (rawSizeZ + 2 * Math.max(0.25, 0.175 * rawSizeZ)) / 83;
    const targetStep = Math.max(0.05, Math.min(estDx, estDy, estDz) * 0.52);

    const maxSamples = 140000;
    const pts = new Float32Array(maxSamples * 3);
    let count = 0;

    const pushPt = (x: number, y: number, z: number) => {
      if (count >= maxSamples) return;
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return;
      pts[count * 3] = x;
      pts[count * 3 + 1] = y;
      pts[count * 3 + 2] = z;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
      count++;
    };

    const vBudget = Math.max(4, Math.floor(maxSamples * 0.25));
    const vStep = vertCount <= 64 ? 1 : Math.max(1, Math.ceil(vertCount / vBudget));
    for (let i = 0; i < vertCount && count < maxSamples; i += vStep) {
      pushPt(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
    }

    const triCount = indices ? Math.floor(indices.length / 3) : Math.floor(vertCount / 3);
    const tBudget = Math.max(1, maxSamples - count);
    const tStep = triCount <= 64 ? 1 : Math.max(1, Math.ceil(triCount / tBudget));

    let meshStep = targetStep;
    let estSamples = 0;
    for (let t = 0; t < triCount; t += tStep) {
      const i0 = (indices ? indices[t * 3] : t * 3) * 3;
      const i1 = (indices ? indices[t * 3 + 1] : t * 3 + 1) * 3;
      const i2 = (indices ? indices[t * 3 + 2] : t * 3 + 2) * 3;
      if (i0 + 2 >= positions.length || i1 + 2 >= positions.length || i2 + 2 >= positions.length) continue;
      estSamples += AircraftSurfaceField.estimateTriangleSamples(
        positions[i0], positions[i0 + 1], positions[i0 + 2],
        positions[i1], positions[i1 + 1], positions[i1 + 2],
        positions[i2], positions[i2 + 1], positions[i2 + 2],
        meshStep
      );
    }
    if (estSamples > tBudget * 0.9) {
      meshStep *= Math.max(1.15, Math.sqrt(estSamples / (tBudget * 0.85)));
    }

    for (let t = 0; t < triCount && count < maxSamples; t += tStep) {
      const i0 = (indices ? indices[t * 3] : t * 3) * 3;
      const i1 = (indices ? indices[t * 3 + 1] : t * 3 + 1) * 3;
      const i2 = (indices ? indices[t * 3 + 2] : t * 3 + 2) * 3;
      if (i0 + 2 >= positions.length || i1 + 2 >= positions.length || i2 + 2 >= positions.length) continue;
      AircraftSurfaceField.sampleTriangle(
        positions[i0], positions[i0 + 1], positions[i0 + 2],
        positions[i1], positions[i1 + 1], positions[i1 + 2],
        positions[i2], positions[i2 + 1], positions[i2 + 2],
        meshStep,
        pushPt
      );
    }

    if (count === 0) return null;
    return new AircraftSurfaceField(pts, count, { minX, maxX, minY, maxY, minZ, maxZ });
  }

  public static fromRawPoints(
    points: Float32Array,
    explicitBounds?: { minX: number; maxX: number; minY: number; maxY: number; minZ: number; maxZ: number }
  ): AircraftSurfaceField | null {
    const pointCount = Math.floor(points.length / 3);
    if (pointCount <= 0) return null;
    let bounds = explicitBounds;
    if (!bounds) {
      let minX = Infinity, maxX = -Infinity;
      let minY = Infinity, maxY = -Infinity;
      let minZ = Infinity, maxZ = -Infinity;
      for (let i = 0; i < pointCount; i++) {
        const x = points[i * 3];
        const y = points[i * 3 + 1];
        const z = points[i * 3 + 2];
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        if (z < minZ) minZ = z;
        if (z > maxZ) maxZ = z;
      }
      bounds = { minX, maxX, minY, maxY, minZ, maxZ };
    }
    return new AircraftSurfaceField(points, pointCount, bounds);
  }

  public static fromProceduralMesh(mesh: Aircraft3DMeshData): AircraftSurfaceField | null {
    if (!mesh.vertices.length || !mesh.faces.length) return null;

    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;
    let minZ = Infinity, maxZ = -Infinity;

    for (const v of mesh.vertices) {
      if (v.x < minX) minX = v.x;
      if (v.x > maxX) maxX = v.x;
      if (v.y < minY) minY = v.y;
      if (v.y > maxY) maxY = v.y;
      if (v.z < minZ) minZ = v.z;
      if (v.z > maxZ) maxZ = v.z;
    }

    const rawSizeX = Math.max(0.5, maxX - minX);
    const rawSizeY = Math.max(0.25, maxY - minY);
    const rawSizeZ = Math.max(0.5, maxZ - minZ);
    const estDx = (rawSizeX + 2 * Math.max(0.25, 0.175 * rawSizeX)) / 83;
    const estDy = (rawSizeY + 2 * Math.max(0.45, 0.175 * rawSizeY)) / 47;
    const estDz = (rawSizeZ + 2 * Math.max(0.25, 0.175 * rawSizeZ)) / 83;
    const targetStep = Math.max(0.05, Math.min(estDx, estDy, estDz) * 0.52);

    const maxSamples = 140000;
    const pts = new Float32Array(maxSamples * 3);
    let count = 0;

    const pushSample = (x: number, y: number, z: number) => {
      if (count >= maxSamples) return;
      pts[count * 3] = x;
      pts[count * 3 + 1] = y;
      pts[count * 3 + 2] = z;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
      count++;
    };

    for (const v of mesh.vertices) {
      pushSample(v.x, v.y, v.z);
    }

    const tBudget = Math.max(1, maxSamples - count);
    let procStep = targetStep;
    let estSamples = 0;
    for (const face of mesh.faces) {
      const idx = face.indices;
      if (idx.length < 3) continue;
      const v0 = mesh.vertices[idx[0]];
      for (let i = 1; i < idx.length - 1; i++) {
        const v1 = mesh.vertices[idx[i]];
        const v2 = mesh.vertices[idx[i + 1]];
        estSamples += AircraftSurfaceField.estimateTriangleSamples(
          v0.x, v0.y, v0.z,
          v1.x, v1.y, v1.z,
          v2.x, v2.y, v2.z,
          procStep
        );
      }
    }
    if (estSamples > tBudget * 0.9) {
      procStep *= Math.max(1.15, Math.sqrt(estSamples / (tBudget * 0.85)));
    }

    for (const face of mesh.faces) {
      const idx = face.indices;
      if (idx.length < 3) continue;
      const v0 = mesh.vertices[idx[0]];
      for (let i = 1; i < idx.length - 1; i++) {
        const v1 = mesh.vertices[idx[i]];
        const v2 = mesh.vertices[idx[i + 1]];
        AircraftSurfaceField.sampleTriangle(
          v0.x, v0.y, v0.z,
          v1.x, v1.y, v1.z,
          v2.x, v2.y, v2.z,
          procStep,
          pushSample
        );
      }
    }

    if (count === 0) return null;
    return new AircraftSurfaceField(pts, count, { minX, maxX, minY, maxY, minZ, maxZ });
  }

  private sampleTrilinearSdf(bx: number, by: number, bz: number): number {
    const fx = Math.max(0, Math.min(this.nx - 1.001, (bx - this.padMinX) * this.invDx));
    const fy = Math.max(0, Math.min(this.ny - 1.001, (by - this.padMinY) * this.invDy));
    const fz = Math.max(0, Math.min(this.nz - 1.001, (bz - this.padMinZ) * this.invDz));

    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const z0 = Math.floor(fz);
    const tx = fx - x0;
    const ty = fy - y0;
    const tz = fz - z0;

    const nx = this.nx;
    const ny = this.ny;
    const strideZ = nx * ny;
    const base = z0 * strideZ + y0 * nx + x0;

    const d000 = this.sdfGrid[base];
    const d100 = this.sdfGrid[base + 1];
    const d010 = this.sdfGrid[base + nx];
    const d110 = this.sdfGrid[base + nx + 1];
    const d001 = this.sdfGrid[base + strideZ];
    const d101 = this.sdfGrid[base + strideZ + 1];
    const d011 = this.sdfGrid[base + strideZ + nx];
    const d111 = this.sdfGrid[base + strideZ + nx + 1];

    const c00 = d000 + (d100 - d000) * tx;
    const c10 = d010 + (d110 - d010) * tx;
    const c01 = d001 + (d101 - d001) * tx;
    const c11 = d011 + (d111 - d011) * tx;

    const c0 = c00 + (c10 - c00) * ty;
    const c1 = c01 + (c11 - c01) * ty;

    return c0 + (c1 - c0) * tz;
  }

  public sampleDist(bx: number, by: number, bz: number): number | null {
    if (
      bx < this.padMinX ||
      bx > this.padMaxX ||
      by < this.padMinY ||
      by > this.padMaxY ||
      bz < this.padMinZ ||
      bz > this.padMaxZ
    ) {
      return null;
    }
    const dist = this.sampleTrilinearSdf(bx, by, bz);
    return dist > 1e4 ? null : dist;
  }

  public sampleNormalAtDist(bx: number, by: number, bz: number, dist: number, out: SurfaceSample): void {
    const epsX = this.dx * 0.7;
    const epsY = this.dy * 0.7;
    const epsZ = this.dz * 0.7;

    let nx = this.sampleTrilinearSdf(bx + epsX, by, bz) - this.sampleTrilinearSdf(bx - epsX, by, bz);
    let ny = this.sampleTrilinearSdf(bx, by + epsY, bz) - this.sampleTrilinearSdf(bx, by - epsY, bz);
    let nz = this.sampleTrilinearSdf(bx, by, bz + epsZ) - this.sampleTrilinearSdf(bx, by, bz - epsZ);

    const nLen = Math.hypot(nx, ny, nz);
    if (nLen > 1e-5) {
      nx /= nLen;
      ny /= nLen;
      nz /= nLen;
    } else {
      nx = 0;
      ny = by >= 0 ? 1 : -1;
      nz = 0;
    }

    out.dist = dist;
    out.nx = nx;
    out.ny = ny;
    out.nz = nz;
    out.inside = dist <= 0.02;
  }

  public sample(bx: number, by: number, bz: number, out: SurfaceSample): boolean {
    const dist = this.sampleDist(bx, by, bz);
    if (dist === null) {
      return false;
    }
    this.sampleNormalAtDist(bx, by, bz, dist, out);
    return true;
  }

  public getSpanSection(bz: number, out: SpanSectionInfo): boolean {
    if (Math.abs(bz) > this.halfSpan * 1.05) return false;
    const sNorm = Math.max(0, Math.min(0.9999, (bz + this.halfSpan) / (2 * this.halfSpan)));
    const sIdx = Math.floor(sNorm * this.spanSlices);
    if (!this.sliceHasGeo[sIdx]) return false;

    const leX = this.sliceLeX[sIdx];
    const teX = this.sliceTeX[sIdx];
    const chord = Math.max(0.6, teX - leX);
    out.leX = leX;
    out.teX = teX;
    out.quarterChordX = leX + 0.25 * chord;
    out.chord = chord;
    out.yMid = this.sliceYMid[sIdx];
    out.thickness = this.sliceThick[sIdx];
    return true;
  }

  public analyzeSpanDistribution(): SurfaceFlowMetrics {
    let minChord = Infinity;
    let maxChord = 0;
    let chordSum = 0;
    let activeSliceCount = 0;

    let centerChordSum = 0;
    let centerThickSum = 0;
    let centerCount = 0;

    let wingChordSum = 0;
    let wingThickSum = 0;
    let wingCount = 0;
    let minWingYMid = Infinity;
    let maxWingYMid = -Infinity;

    for (let s = 0; s < this.spanSlices; s++) {
      if (!this.sliceHasGeo[s]) continue;
      activeSliceCount++;

      const chord = Math.max(0.4, this.sliceTeX[s] - this.sliceLeX[s]);
      const thick = Math.max(0.12, this.sliceThick[s]);
      const yMid = this.sliceYMid[s];

      if (chord < minChord) minChord = chord;
      if (chord > maxChord) maxChord = chord;
      chordSum += chord;

      const sNorm = (s + 0.5) / this.spanSlices;
      const absFrac = Math.abs(sNorm - 0.5) * 2;
      if (absFrac <= 0.24) {
        centerChordSum += chord;
        centerThickSum += thick;
        centerCount++;
      } else if (absFrac <= 0.9) {
        wingChordSum += chord;
        wingThickSum += thick;
        wingCount++;
        if (yMid < minWingYMid) minWingYMid = yMid;
        if (yMid > maxWingYMid) maxWingYMid = yMid;
      }
    }

    if (activeSliceCount === 0) {
      return {
        minChord: this.meanChord,
        maxChord: this.meanChord,
        meanChord: this.meanChord,
        taperRatio: 1,
        centerChord: this.meanChord,
        outboardChord: this.meanChord,
        centerThickness: Math.max(0.2, this.height * 0.3),
        wingMeanThickness: Math.max(0.2, this.height * 0.25),
        fuselageToWingRatio: 1,
        minWingYMid: 0,
        maxWingYMid: 0,
        activeSliceCount: 0,
        effectiveSpanRatio: 0,
      };
    }

    const safeMinChord = Number.isFinite(minChord) ? minChord : this.meanChord;
    const safeMaxChord = Math.max(safeMinChord, maxChord, 0.4);
    const meanChord = chordSum / activeSliceCount;
    const centerChord = centerCount > 0 ? centerChordSum / centerCount : meanChord;
    const outboardChord = wingCount > 0 ? wingChordSum / wingCount : meanChord;
    const centerThickness = centerCount > 0 ? centerThickSum / centerCount : Math.max(0.18, this.height * 0.4);
    const wingMeanThickness = wingCount > 0 ? wingThickSum / wingCount : centerThickness;

    return {
      minChord: safeMinChord,
      maxChord: safeMaxChord,
      meanChord,
      taperRatio: Math.max(0.05, Math.min(1, safeMinChord / safeMaxChord)),
      centerChord,
      outboardChord,
      centerThickness,
      wingMeanThickness,
      fuselageToWingRatio: centerThickness / Math.max(0.12, wingMeanThickness),
      minWingYMid: Number.isFinite(minWingYMid) ? minWingYMid : 0,
      maxWingYMid: Number.isFinite(maxWingYMid) ? maxWingYMid : 0,
      activeSliceCount,
      effectiveSpanRatio: activeSliceCount / this.spanSlices,
    };
  }

  public clear(): void {
    this.sdfGrid.fill(1e5);
    this.sliceLeX.fill(0);
    this.sliceTeX.fill(0);
    this.sliceYMid.fill(0);
    this.sliceThick.fill(0);
    this.sliceHasGeo.fill(0);
  }
}
