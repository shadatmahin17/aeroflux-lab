import * as THREE from 'three';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import type { BoundingBoxDims } from '../../src/lib/calibration.ts';
import type { MeshStatsSummary } from '../../src/shared/cfdContracts.ts';

interface GltfBufferView {
  buffer?: number;
  byteOffset?: number;
  byteLength: number;
  byteStride?: number;
  extensions?: {
    EXT_meshopt_compression?: {
      buffer: number;
      byteOffset?: number;
      byteLength: number;
      byteStride: number;
      count: number;
      mode: 'ATTRIBUTES' | 'TRIANGLES' | 'INDICES';
      filter?: 'NONE' | 'OCTAHEDRAL' | 'QUATERNION' | 'EXPONENTIAL';
    };
  };
}

interface GltfAccessor {
  bufferView?: number;
  byteOffset?: number;
  componentType: number;
  normalized?: boolean;
  count: number;
  type: 'SCALAR' | 'VEC2' | 'VEC3' | 'VEC4' | 'MAT2' | 'MAT3' | 'MAT4';
  sparse?: {
    count: number;
    indices: { bufferView: number; byteOffset?: number; componentType: number };
    values: { bufferView: number; byteOffset?: number };
  };
}

interface GltfPrimitive {
  attributes?: Record<string, number>;
  indices?: number;
  mode?: number;
}

interface GltfMesh {
  primitives?: GltfPrimitive[];
}

interface GltfNode {
  mesh?: number;
  children?: number[];
  matrix?: number[];
  translation?: [number, number, number];
  rotation?: [number, number, number, number];
  scale?: [number, number, number];
}

interface GltfJson {
  scene?: number;
  scenes?: Array<{ nodes?: number[] }>;
  nodes?: GltfNode[];
  meshes?: GltfMesh[];
  accessors?: GltfAccessor[];
  bufferViews?: GltfBufferView[];
  images?: unknown[];
}

export interface ParsedGlbResult {
  /** Vertex positions centered at (0,0,0) and scaled so longest bounding box dimension == 1.0 */
  unitPositions: Float32Array;
  /** Raw world-space vertex positions (uncentered, unscaled) */
  rawPositions: Float32Array;
  /** Triangle indices into unitPositions / rawPositions */
  indices: Uint32Array;
  rawBounds: BoundingBoxDims;
  unitBounds: BoundingBoxDims;
  rawCenter: [number, number, number];
  normScale: number;
  meshStats: MeshStatsSummary;
}

const COMPONENT_BYTE_SIZE: Record<number, number> = {
  5120: 1, // BYTE
  5121: 1, // UNSIGNED_BYTE
  5122: 2, // SHORT
  5123: 2, // UNSIGNED_SHORT
  5125: 4, // UNSIGNED_INT
  5126: 4, // FLOAT
};

const TYPE_NUM_COMPONENTS: Record<string, number> = {
  SCALAR: 1,
  VEC2: 2,
  VEC3: 3,
  VEC4: 4,
  MAT2: 4,
  MAT3: 9,
  MAT4: 16,
};

function readComponentValue(
  view: DataView,
  byteOffset: number,
  componentType: number,
  normalized: boolean
): number {
  switch (componentType) {
    case 5126:
      return view.getFloat32(byteOffset, true);
    case 5125:
      return view.getUint32(byteOffset, true);
    case 5123: {
      const v = view.getUint16(byteOffset, true);
      return normalized ? v / 65535 : v;
    }
    case 5122: {
      const v = view.getInt16(byteOffset, true);
      return normalized ? Math.max(-1, v / 32767) : v;
    }
    case 5121: {
      const v = view.getUint8(byteOffset);
      return normalized ? v / 255 : v;
    }
    case 5120: {
      const v = view.getInt8(byteOffset);
      return normalized ? Math.max(-1, v / 127) : v;
    }
    default:
      return 0;
  }
}

async function resolveBufferViews(
  gltf: GltfJson,
  binChunk: Uint8Array
): Promise<Map<number, Uint8Array>> {
  const views = new Map<number, Uint8Array>();
  const bufferViews = gltf.bufferViews ?? [];

  let meshoptReady = false;
  for (let i = 0; i < bufferViews.length; i++) {
    const bv = bufferViews[i];
    const meshopt = bv.extensions?.EXT_meshopt_compression;
    if (meshopt) {
      if (!meshoptReady) {
        if (!MeshoptDecoder.supported || !MeshoptDecoder.ready) {
          throw new Error('Meshopt WebAssembly decoder is not available in this runtime.');
        }
        await MeshoptDecoder.ready;
        meshoptReady = true;
      }
      const srcOffset = meshopt.byteOffset ?? 0;
      const srcSlice = binChunk.subarray(srcOffset, srcOffset + meshopt.byteLength);
      const target = new Uint8Array(meshopt.count * meshopt.byteStride);
      MeshoptDecoder.decodeGltfBuffer(
        target,
        meshopt.count,
        meshopt.byteStride,
        srcSlice,
        meshopt.mode,
        meshopt.filter ?? 'NONE'
      );
      views.set(i, target);
    } else {
      const offset = bv.byteOffset ?? 0;
      views.set(i, binChunk.subarray(offset, offset + bv.byteLength));
    }
  }

  return views;
}

function readAccessorAsFloat(
  gltf: GltfJson,
  resolvedViews: Map<number, Uint8Array>,
  accessorIdx: number
): Float32Array {
  const acc = gltf.accessors?.[accessorIdx];
  if (!acc) throw new Error(`Missing glTF accessor ${accessorIdx}.`);
  const numComp = TYPE_NUM_COMPONENTS[acc.type] ?? 1;
  const compSize = COMPONENT_BYTE_SIZE[acc.componentType] ?? 4;
  const out = new Float32Array(acc.count * numComp);

  if (acc.bufferView !== undefined) {
    const bv = gltf.bufferViews?.[acc.bufferView];
    const bytes = resolvedViews.get(acc.bufferView);
    if (!bv || !bytes) throw new Error(`Missing glTF bufferView ${acc.bufferView}.`);

    const stride = bv.byteStride && bv.byteStride > 0 ? bv.byteStride : numComp * compSize;
    const baseOffset = acc.byteOffset ?? 0;
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const norm = Boolean(acc.normalized);

    for (let i = 0; i < acc.count; i++) {
      const elemOffset = baseOffset + i * stride;
      for (let c = 0; c < numComp; c++) {
        out[i * numComp + c] = readComponentValue(
          dv,
          elemOffset + c * compSize,
          acc.componentType,
          norm
        );
      }
    }
  }

  if (acc.sparse && acc.sparse.count > 0) {
    const idxBytes = resolvedViews.get(acc.sparse.indices.bufferView);
    const valBytes = resolvedViews.get(acc.sparse.values.bufferView);
    if (idxBytes && valBytes) {
      const idxDv = new DataView(idxBytes.buffer, idxBytes.byteOffset, idxBytes.byteLength);
      const valDv = new DataView(valBytes.buffer, valBytes.byteOffset, valBytes.byteLength);
      const idxCompSize = COMPONENT_BYTE_SIZE[acc.sparse.indices.componentType] ?? 2;
      const idxBase = acc.sparse.indices.byteOffset ?? 0;
      const valBase = acc.sparse.values.byteOffset ?? 0;
      const norm = Boolean(acc.normalized);
      for (let s = 0; s < acc.sparse.count; s++) {
        const targetIndex = Math.round(
          readComponentValue(idxDv, idxBase + s * idxCompSize, acc.sparse.indices.componentType, false)
        );
        if (targetIndex >= 0 && targetIndex < acc.count) {
          for (let c = 0; c < numComp; c++) {
            out[targetIndex * numComp + c] = readComponentValue(
              valDv,
              valBase + (s * numComp + c) * compSize,
              acc.componentType,
              norm
            );
          }
        }
      }
    }
  }

  return out;
}

function readIndicesAsUint32(
  gltf: GltfJson,
  resolvedViews: Map<number, Uint8Array>,
  accessorIdx: number
): Uint32Array {
  const acc = gltf.accessors?.[accessorIdx];
  if (!acc) throw new Error(`Missing glTF index accessor ${accessorIdx}.`);
  const bv = acc.bufferView !== undefined ? gltf.bufferViews?.[acc.bufferView] : undefined;
  const bytes = acc.bufferView !== undefined ? resolvedViews.get(acc.bufferView) : undefined;
  if (!bv || !bytes) throw new Error(`Missing glTF index bufferView ${acc.bufferView}.`);

  const compSize = COMPONENT_BYTE_SIZE[acc.componentType] ?? 2;
  const stride = bv.byteStride && bv.byteStride > 0 ? bv.byteStride : compSize;
  const baseOffset = acc.byteOffset ?? 0;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = new Uint32Array(acc.count);

  for (let i = 0; i < acc.count; i++) {
    const off = baseOffset + i * stride;
    if (acc.componentType === 5125) {
      out[i] = dv.getUint32(off, true);
    } else if (acc.componentType === 5123) {
      out[i] = dv.getUint16(off, true);
    } else if (acc.componentType === 5121) {
      out[i] = dv.getUint8(off);
    } else {
      out[i] = Math.round(readComponentValue(dv, off, acc.componentType, false));
    }
  }
  return out;
}

function getNodeLocalMatrix(node: GltfNode): THREE.Matrix4 {
  const mat = new THREE.Matrix4();
  if (node.matrix && node.matrix.length === 16) {
    mat.fromArray(node.matrix);
    return mat;
  }
  const pos = node.translation
    ? new THREE.Vector3(node.translation[0], node.translation[1], node.translation[2])
    : new THREE.Vector3(0, 0, 0);
  const quat = node.rotation
    ? new THREE.Quaternion(node.rotation[0], node.rotation[1], node.rotation[2], node.rotation[3])
    : new THREE.Quaternion(0, 0, 0, 1);
  const scale = node.scale
    ? new THREE.Vector3(node.scale[0], node.scale[1], node.scale[2])
    : new THREE.Vector3(1, 1, 1);
  mat.compose(pos, quat, scale);
  return mat;
}

/**
 * Parses a binary glTF 2.0 (.glb) buffer in Node.js (including `EXT_meshopt_compression`),
 * flattens its scene node transforms into world-space triangles, and extracts both
 * raw coordinates and origin-centered unit-normalized coordinates (longest side = 1.0).
 */
export async function parseGlbBufferNode(buffer: Uint8Array | ArrayBuffer): Promise<ParsedGlbResult> {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  if (bytes.byteLength < 12) {
    throw new Error('File is too small to be a valid .glb model.');
  }

  const headerDv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = headerDv.getUint32(0, true);
  if (magic !== 0x46546c67) {
    throw new Error('Invalid .glb binary header. Expected glTF 2.0 binary magic.');
  }
  const version = headerDv.getUint32(4, true);
  if (version !== 2) {
    throw new Error(`Unsupported glTF version ${version}. Only glTF 2.0 is supported.`);
  }

  let offset = 12;
  let gltf: GltfJson | null = null;
  let binChunk = new Uint8Array(0);

  while (offset + 8 <= bytes.byteLength) {
    const chunkLength = headerDv.getUint32(offset, true);
    const chunkType = headerDv.getUint32(offset + 4, true);
    const chunkStart = offset + 8;
    const chunkEnd = Math.min(bytes.byteLength, chunkStart + chunkLength);
    if (chunkType === 0x4e4f534a) {
      const jsonText = new TextDecoder().decode(bytes.subarray(chunkStart, chunkEnd));
      gltf = JSON.parse(jsonText) as GltfJson;
    } else if (chunkType === 0x004e4942) {
      binChunk = Uint8Array.from(bytes.subarray(chunkStart, chunkEnd));
    }
    offset = chunkStart + chunkLength;
  }

  if (!gltf || !gltf.meshes || gltf.meshes.length === 0) {
    throw new Error('No 3D mesh geometry found inside this .glb file.');
  }

  const resolvedViews = await resolveBufferViews(gltf, binChunk);

  const meshPlacements: Array<{ meshIdx: number; worldMatrix: THREE.Matrix4 }> = [];
  const nodes = gltf.nodes ?? [];
  const visited = new Set<number>();

  const visitNode = (nodeIdx: number, parentMat: THREE.Matrix4) => {
    if (visited.has(nodeIdx) || nodeIdx < 0 || nodeIdx >= nodes.length) return;
    visited.add(nodeIdx);
    const node = nodes[nodeIdx];
    const worldMat = new THREE.Matrix4().multiplyMatrices(parentMat, getNodeLocalMatrix(node));
    if (node.mesh !== undefined && gltf?.meshes?.[node.mesh]) {
      meshPlacements.push({ meshIdx: node.mesh, worldMatrix: worldMat });
    }
    if (node.children) {
      for (const childIdx of node.children) {
        visitNode(childIdx, worldMat);
      }
    }
  };

  const sceneIdx = gltf.scene ?? 0;
  const rootNodes = gltf.scenes?.[sceneIdx]?.nodes;
  const identity = new THREE.Matrix4();
  if (rootNodes && rootNodes.length > 0) {
    for (const rootIdx of rootNodes) {
      visitNode(rootIdx, identity);
    }
  } else if (nodes.length > 0) {
    const referenced = new Set<number>();
    for (const n of nodes) {
      for (const c of n.children ?? []) referenced.add(c);
    }
    for (let i = 0; i < nodes.length; i++) {
      if (!referenced.has(i)) visitNode(i, identity);
    }
  } else {
    for (let m = 0; m < gltf.meshes.length; m++) {
      meshPlacements.push({ meshIdx: m, worldMatrix: identity.clone() });
    }
  }

  if (meshPlacements.length === 0) {
    throw new Error('No active mesh nodes found inside this .glb file.');
  }

  const posChunks: Float32Array[] = [];
  const idxChunks: Uint32Array[] = [];
  let vertexOffset = 0;
  let meshCount = 0;
  let totalVertices = 0;
  let totalTriangles = 0;
  const vTmp = new THREE.Vector3();

  for (const { meshIdx, worldMatrix } of meshPlacements) {
    const mesh = gltf.meshes[meshIdx];
    if (!mesh?.primitives?.length) continue;

    const flipWinding = worldMatrix.determinant() < 0;
    for (const prim of mesh.primitives) {
      const posAccIdx = prim.attributes?.POSITION;
      if (posAccIdx === undefined) continue;
      const localPos = readAccessorAsFloat(gltf, resolvedViews, posAccIdx);
      const vertCount = Math.floor(localPos.length / 3);
      if (vertCount === 0) continue;

      const mode = prim.mode ?? 4;
      if (mode !== 4 && mode !== 5 && mode !== 6) continue;

      const worldPos = new Float32Array(vertCount * 3);
      for (let i = 0; i < vertCount; i++) {
        vTmp
          .set(localPos[i * 3], localPos[i * 3 + 1], localPos[i * 3 + 2])
          .applyMatrix4(worldMatrix);
        worldPos[i * 3] = Number.isFinite(vTmp.x) ? vTmp.x : 0;
        worldPos[i * 3 + 1] = Number.isFinite(vTmp.y) ? vTmp.y : 0;
        worldPos[i * 3 + 2] = Number.isFinite(vTmp.z) ? vTmp.z : 0;
      }

      const rawIdx =
        prim.indices !== undefined
          ? readIndicesAsUint32(gltf, resolvedViews, prim.indices)
          : null;
      const indexCount = rawIdx ? rawIdx.length : vertCount;
      const getIndex = (k: number) => (rawIdx ? rawIdx[k] : k);

      const triIndices: number[] = [];
      if (mode === 4) {
        const usable = Math.floor(indexCount / 3) * 3;
        for (let i = 0; i < usable; i += 3) {
          const i0 = vertexOffset + getIndex(i);
          const i1 = vertexOffset + getIndex(i + 1);
          const i2 = vertexOffset + getIndex(i + 2);
          if (flipWinding) {
            triIndices.push(i0, i2, i1);
          } else {
            triIndices.push(i0, i1, i2);
          }
        }
      } else if (mode === 5) {
        for (let i = 0; i + 2 < indexCount; i++) {
          const a = vertexOffset + getIndex(i);
          const b = vertexOffset + getIndex(i + 1);
          const c = vertexOffset + getIndex(i + 2);
          const even = i % 2 === 0;
          const flip = even ? flipWinding : !flipWinding;
          if (flip) triIndices.push(a, c, b);
          else triIndices.push(a, b, c);
        }
      } else if (mode === 6 && indexCount >= 3) {
        const a = vertexOffset + getIndex(0);
        for (let i = 1; i + 1 < indexCount; i++) {
          const b = vertexOffset + getIndex(i);
          const c = vertexOffset + getIndex(i + 1);
          if (flipWinding) triIndices.push(a, c, b);
          else triIndices.push(a, b, c);
        }
      }

      if (triIndices.length < 3) continue;
      posChunks.push(worldPos);
      idxChunks.push(new Uint32Array(triIndices));
      vertexOffset += vertCount;
      totalVertices += vertCount;
      totalTriangles += Math.floor(triIndices.length / 3);
      meshCount++;
    }
  }

  if (meshCount === 0 || totalVertices === 0 || totalTriangles === 0) {
    throw new Error('No 3D mesh geometry found inside this .glb file.');
  }

  const rawPositions = new Float32Array(totalVertices * 3);
  let pCursor = 0;
  for (const chunk of posChunks) {
    rawPositions.set(chunk, pCursor);
    pCursor += chunk.length;
  }

  const indices = new Uint32Array(totalTriangles * 3);
  let iCursor = 0;
  for (const chunk of idxChunks) {
    indices.set(chunk, iCursor);
    iCursor += chunk.length;
  }

  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < totalVertices; i++) {
    const x = rawPositions[i * 3];
    const y = rawPositions[i * 3 + 1];
    const z = rawPositions[i * 3 + 2];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }

  const sizeX = maxX - minX;
  const sizeY = maxY - minY;
  const sizeZ = maxZ - minZ;
  const longest = Math.max(sizeX, sizeY, sizeZ);
  if (!Number.isFinite(longest) || longest <= 1e-6) {
    throw new Error('Model bounding box is degenerate.');
  }

  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  const cz = 0.5 * (minZ + maxZ);
  const normScale = 1.0 / longest;

  const unitPositions = new Float32Array(totalVertices * 3);
  for (let i = 0; i < totalVertices; i++) {
    unitPositions[i * 3] = (rawPositions[i * 3] - cx) * normScale;
    unitPositions[i * 3 + 1] = (rawPositions[i * 3 + 1] - cy) * normScale;
    unitPositions[i * 3 + 2] = (rawPositions[i * 3 + 2] - cz) * normScale;
  }

  return {
    unitPositions,
    rawPositions,
    indices,
    rawBounds: {
      x: Number(sizeX.toFixed(4)),
      y: Number(sizeY.toFixed(4)),
      z: Number(sizeZ.toFixed(4)),
    },
    unitBounds: {
      x: Number((sizeX * normScale).toFixed(4)),
      y: Number((sizeY * normScale).toFixed(4)),
      z: Number((sizeZ * normScale).toFixed(4)),
    },
    rawCenter: [cx, cy, cz],
    normScale,
    meshStats: {
      meshCount,
      vertexCount: totalVertices,
      triangleCount: totalTriangles,
      optimizedTextures: gltf.images?.length ?? 0,
    },
  };
}

/**
 * Uniformly scales and centers a raw Float32Array vertex buffer to canonical wind-tunnel
 * space (longest dimension = `canonicalMaxDim`, aerodynamic center at `acLengthFraction` aft of nose).
 */
export function normalizePositionsToTunnel(
  positions: Float32Array,
  canonicalMaxDim = 10.0,
  acLengthFraction = 0.35
): Float32Array {
  const count = Math.floor(positions.length / 3);
  if (count === 0) return positions;

  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < count; i++) {
    const x = positions[i * 3];
    const y = positions[i * 3 + 1];
    const z = positions[i * 3 + 2];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }

  const sizeX = maxX - minX;
  const sizeY = maxY - minY;
  const sizeZ = maxZ - minZ;
  const rawMax = Math.max(sizeX, sizeY, sizeZ);
  const s = rawMax > 1e-6 && Number.isFinite(rawMax) ? canonicalMaxDim / rawMax : 1.0;

  const acX = minX + acLengthFraction * sizeX;
  const acY = 0.5 * (minY + maxY);
  const acZ = 0.5 * (minZ + maxZ);

  const out = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    out[i * 3] = (positions[i * 3] - acX) * s;
    out[i * 3 + 1] = (positions[i * 3 + 1] - acY) * s;
    out[i * 3 + 2] = (positions[i * 3 + 2] - acZ) * s;
  }
  return out;
}
