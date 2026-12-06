import * as THREE from 'three';
import { MeshBVH } from 'three-mesh-bvh';
import type { HitPointInfo } from 'three-mesh-bvh';
import type { AircraftSurfaceField, SurfaceSample } from './AircraftSurfaceField.ts';

export interface ColliderPoint {
  x: number;
  y: number;
  z: number;
}

export interface ColliderVelocity {
  u: number;
  v: number;
  w: number;
}

const _queryPt = new THREE.Vector3();
const _hit: HitPointInfo = { point: new THREE.Vector3(), distance: 0, faceIndex: 0 };
const _vA = new THREE.Vector3();
const _vB = new THREE.Vector3();
const _vC = new THREE.Vector3();
const _tri = new THREE.Triangle();
const _faceNormal = new THREE.Vector3();
const _diff = new THREE.Vector3();
const _sfNormal = new THREE.Vector3();
const _sfSample: SurfaceSample = { dist: 0, nx: 0, ny: 1, nz: 0, inside: false };

export class MeshBvhCollider {
  public readonly bvh: MeshBVH;
  public readonly geometry: THREE.BufferGeometry;
  public readonly boundingBox: THREE.Box3;

  private readonly posAttr: THREE.BufferAttribute;
  private readonly idxAttr: THREE.BufferAttribute | null;
  private readonly minX: number;
  private readonly minY: number;
  private readonly minZ: number;
  private readonly maxX: number;
  private readonly maxY: number;
  private readonly maxZ: number;

  private constructor(
    bvh: MeshBVH,
    geometry: THREE.BufferGeometry,
    boundingBox: THREE.Box3
  ) {
    this.bvh = bvh;
    this.geometry = geometry;
    this.boundingBox = boundingBox.clone();
    this.posAttr = geometry.attributes.position as THREE.BufferAttribute;
    this.idxAttr = geometry.index ? (geometry.index as THREE.BufferAttribute) : null;
    this.minX = this.boundingBox.min.x;
    this.minY = this.boundingBox.min.y;
    this.minZ = this.boundingBox.min.z;
    this.maxX = this.boundingBox.max.x;
    this.maxY = this.boundingBox.max.y;
    this.maxZ = this.boundingBox.max.z;
  }

  public static fromRawTriangles(
    positions: Float32Array,
    indices?: Uint32Array | null
  ): MeshBvhCollider | null {
    const vertCount = Math.floor(positions.length / 3);
    if (vertCount < 3) return null;

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(positions), 3));
    if (indices && indices.length >= 3) {
      geo.setIndex(new THREE.BufferAttribute(new Uint32Array(indices), 1));
    }
    geo.computeBoundingBox();

    const bvh = new MeshBVH(geo, { targetLeafSize: 10 });
    (geo as THREE.BufferGeometry & { boundsTree?: MeshBVH }).boundsTree = bvh;
    return new MeshBvhCollider(bvh, geo, geo.boundingBox ?? new THREE.Box3());
  }

  private readFaceNormal(faceIndex: number, outNormal: THREE.Vector3): boolean {
    const base = faceIndex * 3;
    const i0 = this.idxAttr ? this.idxAttr.getX(base) : base;
    const i1 = this.idxAttr ? this.idxAttr.getX(base + 1) : base + 1;
    const i2 = this.idxAttr ? this.idxAttr.getX(base + 2) : base + 2;

    if (i2 >= this.posAttr.count) return false;
    _vA.fromBufferAttribute(this.posAttr, i0);
    _vB.fromBufferAttribute(this.posAttr, i1);
    _vC.fromBufferAttribute(this.posAttr, i2);
    _tri.set(_vA, _vB, _vC).getNormal(outNormal);
    return outNormal.lengthSq() > 1e-10;
  }

  public isPointInsideOrNear(
    bx: number,
    by: number,
    bz: number,
    clearance: number,
    sf?: AircraftSurfaceField | null
  ): boolean {
    if (
      bx < this.minX - clearance ||
      bx > this.maxX + clearance ||
      by < this.minY - clearance ||
      by > this.maxY + clearance ||
      bz < this.minZ - clearance ||
      bz > this.maxZ + clearance
    ) {
      return false;
    }

    if (sf && sf.sample(bx, by, bz, _sfSample) && _sfSample.dist < clearance) {
      return true;
    }

    const hit = this.bvh.closestPointToPoint(_queryPt.set(bx, by, bz), _hit, 0, clearance);
    if (hit !== null) {
      return true;
    }

    const deepHit = this.bvh.closestPointToPoint(_queryPt.set(bx, by, bz), _hit);
    if (deepHit !== null && this.readFaceNormal(deepHit.faceIndex, _faceNormal)) {
      _diff.subVectors(_queryPt, deepHit.point);
      if (_diff.dot(_faceNormal) < -1e-4) {
        return true;
      }
    }

    return false;
  }

  public deflectWorldPointAndVelocity(
    pos: ColliderPoint,
    vel: ColliderVelocity | null,
    aoaDeg: number,
    clearance: number,
    sf?: AircraftSurfaceField | null
  ): boolean {
    const aoaRad = (aoaDeg * Math.PI) / 180;
    const sinA = Math.sin(aoaRad);
    const cosA = Math.cos(aoaRad);

    const bx = pos.x * cosA - pos.y * sinA;
    const by = pos.x * sinA + pos.y * cosA;
    const bz = pos.z;

    const searchMax = clearance * 1.5;
    if (
      bx < this.minX - searchMax ||
      bx > this.maxX + searchMax ||
      by < this.minY - searchMax ||
      by > this.maxY + searchMax ||
      bz < this.minZ - searchMax ||
      bz > this.maxZ + searchMax
    ) {
      return false;
    }

    const hasSf = sf ? sf.sample(bx, by, bz, _sfSample) : false;
    if (hasSf && _sfSample.dist > searchMax + sf!.cellSize * 1.75) {
      return false;
    }

    let hit = this.bvh.closestPointToPoint(_queryPt.set(bx, by, bz), _hit, 0, searchMax);

    if (!hit && hasSf && _sfSample.dist < 0) {
      hit = this.bvh.closestPointToPoint(_queryPt.set(bx, by, bz), _hit);
    }

    if (!hit) {
      return false;
    }

    const hasFaceNormal = this.readFaceNormal(hit.faceIndex, _faceNormal);
    _diff.subVectors(_queryPt, hit.point);

    let isInside = hasSf && _sfSample.dist < 0;
    if (!isInside && hasFaceNormal && hit.distance > 1e-5 && _diff.dot(_faceNormal) < -1e-4) {
      if (!hasSf || _sfSample.dist <= clearance * 0.9) {
        isInside = true;
      }
    }

    if (!isInside && hit.distance >= clearance) {
      return false;
    }

    let nbx = 0;
    let nby = 1;
    let nbz = 0;

    if (hasFaceNormal) {
      nbx = _faceNormal.x;
      nby = _faceNormal.y;
      nbz = _faceNormal.z;
      if (hasSf) {
        _sfNormal.set(_sfSample.nx, _sfSample.ny, _sfSample.nz);
        if (_sfNormal.lengthSq() > 0.25 && _faceNormal.dot(_sfNormal) < 0) {
          nbx = -nbx;
          nby = -nby;
          nbz = -nbz;
        }
      } else if (!isInside && hit.distance > 1e-5 && _diff.dot(_faceNormal) < 0) {
        nbx = -nbx;
        nby = -nby;
        nbz = -nbz;
      }
    } else if (hit.distance > 1e-5) {
      const invD = 1 / hit.distance;
      nbx = _diff.x * invD * (isInside ? -1 : 1);
      nby = _diff.y * invD * (isInside ? -1 : 1);
      nbz = _diff.z * invD * (isInside ? -1 : 1);
    } else if (hasSf) {
      nbx = _sfSample.nx;
      nby = _sfSample.ny;
      nbz = _sfSample.nz;
    }

    if (!isInside && hit.distance > 1e-4) {
      const invD = 1 / hit.distance;
      const rx = _diff.x * invD;
      const ry = _diff.y * invD;
      const rz = _diff.z * invD;
      if (rx * nbx + ry * nby + rz * nbz > 0) {
        nbx = rx;
        nby = ry;
        nbz = rz;
      }
    }

    const nLen = Math.hypot(nbx, nby, nbz);
    if (nLen > 1e-6) {
      nbx /= nLen;
      nby /= nLen;
      nbz /= nLen;
    } else {
      nbx = 0;
      nby = 1;
      nbz = 0;
    }

    const targetDist = clearance + 0.008;
    const outBx = hit.point.x + nbx * targetDist;
    const outBy = hit.point.y + nby * targetDist;
    const outBz = hit.point.z + nbz * targetDist;

    pos.x = outBx * cosA + outBy * sinA;
    pos.y = -outBx * sinA + outBy * cosA;
    pos.z = outBz;

    if (vel) {
      const wnx = nbx * cosA + nby * sinA;
      const wny = -nbx * sinA + nby * cosA;
      const wnz = nbz;
      const vDotN = vel.u * wnx + vel.v * wny + vel.w * wnz;
      if (vDotN < 0) {
        vel.u -= vDotN * wnx;
        vel.v -= vDotN * wny;
        vel.w -= vDotN * wnz;
      }
    }

    return true;
  }

  public dispose(): void {
    (this.geometry as THREE.BufferGeometry & { boundsTree?: MeshBVH }).boundsTree = undefined;
    this.geometry.dispose();
  }
}
