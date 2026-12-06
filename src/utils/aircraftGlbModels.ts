import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { AircraftModelType } from '../types/aerodynamics';
import { computeSurfaceHeatmapRemoteFast } from '../services/cfd3dClient';
import type { ProceduralMeshResponse, SurfaceHeatmapMeta } from '../shared/cfdContracts';

export interface GlbModelMetadata {
  id: AircraftModelType;
  name: string;
  glbPath: string;
  targetLength: number;
  rotationOffset: [number, number, number];
  positionOffset: [number, number, number];
  scaleMultiplier: number;
  fileSizeLabel: string;
  meshCountLabel: string;
  sourceCredit: string;
}

export const GLB_MODEL_REGISTRY: Record<string, GlbModelMetadata> = {
  airliner: {
    id: 'airliner',
    name: 'Boeing 787 Dreamliner',
    glbPath: '/models/boeing_787.glb',
    targetLength: 14.5,
    // Boeing 787 CAD has length on X (nose at +X): rotate 180 deg to point nose directly into oncoming flow (-X)
    rotationOffset: [0, Math.PI, 0],
    positionOffset: [0, 0, 0],
    scaleMultiplier: 1.0,
    fileSizeLabel: '3.9 MB CAD',
    meshCountLabel: '1,872 Meshes',
    sourceCredit: 'High-detail Boeing 787 commercial airliner CAD model',
  },
  concorde: {
    id: 'concorde',
    name: 'Concorde SST (Supersonic)',
    glbPath: '/models/concorde_free_with_interior.glb',
    targetLength: 15.0,
    // Concorde CAD has needle nose natively pointing upstream (-X) and tail downstream (+X)
    rotationOffset: [0, 0, 0],
    positionOffset: [0, 0, 0],
    scaleMultiplier: 1.0,
    fileSizeLabel: '755 KB PBR',
    meshCountLabel: '37 Meshes & Interior',
    sourceCredit: 'Concorde SST Mach 2.0 CAD model with passenger cabin',
  },
  naca2412: {
    id: 'naca2412',
    name: 'Airfoil Section 3D',
    glbPath: '/models/airfoil.glb',
    targetLength: 9.5,
    // Airfoil CAD: maps thick leading edge to -X and sharp trailing edge to +X with span on Z
    rotationOffset: [Math.PI / 2, 0, -Math.PI / 2],
    positionOffset: [0, 0, 0],
    scaleMultiplier: 1.0,
    fileSizeLabel: '11.4 KB Mesh',
    meshCountLabel: '1 Lifting Surface',
    sourceCredit: 'Precision aerodynamic 3D airfoil boundary wing section',
  },
  f22: {
    id: 'f22',
    name: 'F-22 Raptor Stealth Fighter',
    glbPath: '/models/f22_raptor.glb',
    targetLength: 13.0,
    // F-22 native CAD nose is at +X: rotate 180 deg to face oncoming wind (-X)
    rotationOffset: [0, Math.PI, 0],
    positionOffset: [0, 0, 0],
    scaleMultiplier: 1.0,
    fileSizeLabel: '741 KB PBR',
    meshCountLabel: '8 Airframe Groups',
    sourceCredit: '5th-Gen Stealth Fighter CAD Mesh by bohmerang',
  },
};

// In-memory cache for parsed GLTF scenes (stored in normalized tunnel space)
const gltfCache = new Map<string, THREE.Group>();

// Module-level scratch math helpers (zero per-call / per-frame allocations)
const _normBox = new THREE.Box3();
const _normSize = new THREE.Vector3();
const _hmNormalMatrix = new THREE.Matrix3();
const _hmPosTmp = new THREE.Vector3();
const _hmWorldNormal = new THREE.Vector3();
const _hmRootInv = new THREE.Matrix4();
const _hmRelMat = new THREE.Matrix4();

interface HeatmapRootCache {
  meshKey: string;
  totalVerts: number;
  meshEntries: Array<{ mesh: THREE.Mesh; count: number; offset: number }>;
  allPositions: Float32Array;
  allNormals: Float32Array;
  lastResultKey: string | null;
  hasComputedColors: boolean;
}

const heatmapRootCache = new WeakMap<THREE.Group, HeatmapRootCache>();
let heatmapRootSeq = 1;
const heatmapRootIdMap = new WeakMap<THREE.Group, number>();

export function createSharedHeatmapMaterial(): THREE.MeshStandardMaterial {
  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.34,
    metalness: 0.14,
    side: THREE.DoubleSide,
  });
  mat.userData.isSharedPoolMaterial = true;
  return mat;
}

export function createSharedWireframeMaterial(): THREE.ShaderMaterial {
  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uTransition: { value: 1.0 },
    },
    vertexShader: `
      varying vec3 vNormalView;
      varying vec3 vViewPos;
      void main() {
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vViewPos = -mvPos.xyz;
        vNormalView = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      uniform float uTransition;
      varying vec3 vNormalView;
      varying vec3 vViewPos;
      void main() {
        vec3 N = normalize(vNormalView);
        vec3 V = normalize(vViewPos);
        float ndotv = clamp(abs(dot(N, V)), 0.0, 1.0);
        float facing = gl_FrontFacing ? (0.48 + 0.52 * (1.0 - ndotv * 0.45)) : 0.18;
        vec3 col = mix(vec3(0.08, 0.52, 0.85), vec3(0.35, 0.84, 1.0), facing);
        gl_FragColor = vec4(col, facing * 0.85 * uTransition);
      }
    `,
    wireframe: true,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  mat.userData.isSharedPoolMaterial = true;
  return mat;
}

export function createSharedXrayMaterial(): THREE.ShaderMaterial {
  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uTransition: { value: 1.0 },
    },
    vertexShader: `
      varying vec3 vNormalView;
      varying vec3 vViewPos;
      void main() {
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vViewPos = -mvPos.xyz;
        vNormalView = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      uniform float uTransition;
      varying vec3 vNormalView;
      varying vec3 vViewPos;
      void main() {
        vec3 N = normalize(vNormalView);
        vec3 V = normalize(vViewPos);
        float ndotv = clamp(abs(dot(N, V)), 0.0, 1.0);
        float fresnel = pow(1.0 - ndotv, 2.15);
        vec3 deepBody = vec3(0.03, 0.28, 0.52);
        vec3 rimGlow = vec3(0.45, 0.88, 1.0);
        vec3 col = mix(deepBody, rimGlow, clamp(fresnel * 1.25, 0.0, 1.0));
        float alpha = (0.045 + 0.54 * fresnel) * uTransition;
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.68));
      }
    `,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  mat.userData.isSharedPoolMaterial = true;
  return mat;
}

export interface NormalizedTunnelBounds {
  size: THREE.Vector3;
  min: THREE.Vector3;
  max: THREE.Vector3;
  scaleApplied: number;
}

export interface OptimizedGroupStats {
  meshCount: number;
  vertexCount: number;
  triangleCount: number;
  optimizedTextures: number;
}

/**
 * Uniformly scales `root` so its longest bounding-box dimension equals `canonicalMaxDim`
 * (default 10.0 tunnel units) and translates it so its aerodynamic center
 * (acLengthFraction of length aft of nose, centered in Y and Z) sits at world origin (0, 0, 0).
 */
export function normalizeAircraftGroupToTunnel(
  root: THREE.Object3D,
  canonicalMaxDim = 10.0,
  acLengthFraction = 0.35
): NormalizedTunnelBounds {
  root.updateMatrixWorld(true);
  _normBox.setFromObject(root);
  _normBox.getSize(_normSize);

  const rawMax = Math.max(_normSize.x, _normSize.y, _normSize.z);
  const s = rawMax > 1e-6 && Number.isFinite(rawMax) ? canonicalMaxDim / rawMax : 1.0;

  const acX = _normBox.min.x + acLengthFraction * _normSize.x;
  const acY = 0.5 * (_normBox.min.y + _normBox.max.y);
  const acZ = 0.5 * (_normBox.min.z + _normBox.max.z);

  root.scale.multiplyScalar(s);
  root.position.set(
    (root.position.x - acX) * s,
    (root.position.y - acY) * s,
    (root.position.z - acZ) * s
  );
  root.updateMatrixWorld(true);

  _normBox.setFromObject(root);
  const outSize = new THREE.Vector3();
  _normBox.getSize(outSize);

  return {
    size: outSize,
    min: _normBox.min.clone(),
    max: _normBox.max.clone(),
    scaleApplied: s,
  };
}

/**
 * Optimizes uploaded or parsed GLTF/Three.js scene graphs for smooth 60 FPS interaction:
 * - Prunes empty non-mesh helper nodes
 * - Computes missing vertex normals, bounding boxes, and bounding spheres with frustumCulled = true
 * - Downscales oversized embedded textures (> 1024px) to protect mobile/WebGL VRAM
 * - Disables costly shadow passes and freezes static matrices on ultra-high-poly meshes (> 120k tris)
 */
export function optimizeUploadedThreeGroup(rawScene: THREE.Object3D): OptimizedGroupStats {
  let meshCount = 0;
  let vertexCount = 0;
  let triangleCount = 0;
  let optimizedTextures = 0;

  const meshes: THREE.Mesh[] = [];
  const meshDescendantMap = new WeakSet<THREE.Object3D>();
  const emptyNodes: THREE.Object3D[] = [];

  rawScene.traverse((child) => {
    if ((child as THREE.Mesh).isMesh) {
      const mesh = child as THREE.Mesh;
      const pos = mesh.geometry?.attributes?.position;
      if (!pos || pos.count === 0) {
        emptyNodes.push(mesh);
        return;
      }
      meshCount++;
      vertexCount += pos.count;
      const idx = mesh.geometry.index;
      triangleCount += idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3);
      meshes.push(mesh);

      let p: THREE.Object3D | null = mesh;
      while (p) {
        meshDescendantMap.add(p);
        p = p.parent;
      }
    }
  });

  rawScene.traverse((child) => {
    if (child !== rawScene && !meshDescendantMap.has(child) && !(child as THREE.Light).isLight) {
      emptyNodes.push(child);
    }
  });

  for (const node of emptyNodes) {
    node.parent?.remove(node);
  }

  const processedTextures = new WeakSet<THREE.Texture>();
  const maybeDownscaleTexture = (tex: THREE.Texture | null | undefined) => {
    if (!tex || processedTextures.has(tex)) return;
    processedTextures.add(tex);
    if (typeof document === 'undefined') return;
    const img = tex.image as { width?: number; height?: number } | undefined;
    if (!img || !img.width || !img.height) return;
    const maxEdge = Math.max(img.width, img.height);
    if (maxEdge <= 1024) return;
    try {
      const scale = 1024 / maxEdge;
      const w = Math.max(1, Math.round(img.width * scale));
      const h = Math.max(1, Math.round(img.height * scale));
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(img as CanvasImageSource, 0, 0, w, h);
      tex.image = canvas;
      tex.needsUpdate = true;
      optimizedTextures++;
    } catch {
      // Skip non-canvas-drawable images (e.g. compressed/data textures)
    }
  };

  const isHeavyPoly = triangleCount > 120_000;

  for (const mesh of meshes) {
    const geo = mesh.geometry;
    if (geo) {
      if (!geo.attributes.normal) {
        geo.computeVertexNormals();
      }
      if (!geo.boundingBox) geo.computeBoundingBox();
      if (!geo.boundingSphere) geo.computeBoundingSphere();
    }

    mesh.frustumCulled = true;
    if (isHeavyPoly) {
      mesh.castShadow = false;
      mesh.receiveShadow = false;
      mesh.matrixAutoUpdate = false;
      mesh.updateMatrix();
    } else {
      mesh.castShadow = true;
      mesh.receiveShadow = true;
    }

    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const m of mats) {
      if (!m) continue;
      const std = m as THREE.MeshStandardMaterial;
      maybeDownscaleTexture(std.map);
      maybeDownscaleTexture(std.normalMap);
      maybeDownscaleTexture(std.roughnessMap);
      maybeDownscaleTexture(std.metalnessMap);
      maybeDownscaleTexture(std.aoMap);
      maybeDownscaleTexture(std.emissiveMap);
    }
  }

  return { meshCount, vertexCount, triangleCount, optimizedTextures };
}

/**
 * Safely disposes Three.js materials, cached shading variants, and optionally geometries/textures
 * inside a group so swapping or removing `.glb` models does not leak WebGL VRAM.
 */
export function disposeThreeGroupResources(
  root: THREE.Object3D | null | undefined,
  options: { disposeGeometries?: boolean; disposeMaterials?: boolean; disposeTextures?: boolean } = {}
): void {
  if (!root) return;
  const { disposeGeometries = false, disposeMaterials = true, disposeTextures = false } = options;

  const disposeMat = (mat: THREE.Material | null | undefined) => {
    if (!mat || mat.userData?.isSharedPoolMaterial) return;
    if (disposeTextures) {
      const std = mat as THREE.MeshStandardMaterial;
      std.map?.dispose();
      std.normalMap?.dispose();
      std.roughnessMap?.dispose();
      std.metalnessMap?.dispose();
      std.aoMap?.dispose();
      std.emissiveMap?.dispose();
    }
    mat.dispose();
  };

  root.traverse((child) => {
    const mesh = child as THREE.Mesh;
    if (!mesh.isMesh) return;

    if (disposeGeometries && mesh.geometry) {
      mesh.geometry.dispose();
    }

    if (disposeMaterials) {
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const m of mats) disposeMat(m);
      if (mesh.userData.originalMaterial && mesh.userData.originalMaterial !== mesh.material) {
        const orig = Array.isArray(mesh.userData.originalMaterial)
          ? mesh.userData.originalMaterial
          : [mesh.userData.originalMaterial];
        for (const m of orig) disposeMat(m);
      }
      if (mesh.userData.heatmapMaterial) {
        disposeMat(mesh.userData.heatmapMaterial as THREE.Material);
        mesh.userData.heatmapMaterial = undefined;
      }
      if (mesh.userData.wireframeMaterial) {
        disposeMat(mesh.userData.wireframeMaterial as THREE.Material);
        mesh.userData.wireframeMaterial = undefined;
      }
      if (mesh.userData.xrayMaterial) {
        disposeMat(mesh.userData.xrayMaterial as THREE.Material);
        mesh.userData.xrayMaterial = undefined;
      }
    }
  });
}

/**
 * Loads a GLB model with automatic centering, bounding-box normalization (maxDim = 10.0,
 * aerodynamic center at 35% aft of nose), and airflow axis alignment (nose towards -X).
 */
export function loadGlbAircraftModel(
  modelType: AircraftModelType,
  onProgress?: (progressPercent: number) => void
): Promise<{ root: THREE.Group; metadata: GlbModelMetadata }> {
  return new Promise((resolve, reject) => {
    const meta = GLB_MODEL_REGISTRY[modelType];
    if (!meta) {
      reject(new Error(`No GLB model configured for type: ${modelType}`));
      return;
    }

    const cached = gltfCache.get(modelType);
    if (cached) {
      if (onProgress) onProgress(100);
      resolve({ root: cached, metadata: meta });
      return;
    }

    const loader = new GLTFLoader();
    loader.setMeshoptDecoder(MeshoptDecoder);

    loader.load(
      meta.glbPath,
      (gltf) => {
        const rawScene = gltf.scene;
        optimizeUploadedThreeGroup(rawScene);

        const wrapper = new THREE.Group();
        wrapper.name = `GLB_${modelType}_Wrapper`;

        const box = new THREE.Box3().setFromObject(rawScene);
        const center = new THREE.Vector3();
        box.getCenter(center);

        // Center the raw scene at origin before orientation alignment
        rawScene.position.sub(center);

        const innerGroup = new THREE.Group();
        innerGroup.name = `GLB_${modelType}_Inner`;
        innerGroup.add(rawScene);

        // Apply metadata rotation to align nose cleanly into oncoming wind (-X)
        innerGroup.rotation.set(
          meta.rotationOffset[0],
          meta.rotationOffset[1],
          meta.rotationOffset[2]
        );
        innerGroup.position.set(
          meta.positionOffset[0],
          meta.positionOffset[1],
          meta.positionOffset[2]
        );

        wrapper.add(innerGroup);

        // Normalize uniformly to canonical 10.0 tunnel units with aerodynamic center at 35% length
        normalizeAircraftGroupToTunnel(wrapper, 10.0, 0.35);

        // Preserve original materials and vertex data references
        wrapper.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            const mesh = child as THREE.Mesh;
            mesh.userData.originalMaterial = mesh.material;
            if (mesh.geometry && !mesh.geometry.attributes.normal) {
              mesh.geometry.computeVertexNormals();
            }
          }
        });

        gltfCache.set(modelType, wrapper);
        resolve({ root: wrapper, metadata: meta });
      },
      (xhr) => {
        if (xhr.total > 0 && onProgress) {
          onProgress(Math.round((xhr.loaded / xhr.total) * 100));
        }
      },
      (error) => {
        console.error(`Failed to load GLB model for ${modelType} from ${meta.glbPath}:`, error);
        reject(error);
      }
    );
  });
}

function getOrBuildHeatmapRootCache(
  root: THREE.Group,
  modelType: string
): HeatmapRootCache {
  const existing = heatmapRootCache.get(root);
  if (existing) return existing;

  root.updateMatrixWorld(true);
  _hmRootInv.copy(root.matrixWorld).invert();

  const meshEntries: Array<{ mesh: THREE.Mesh; count: number; offset: number }> = [];
  let totalVerts = 0;

  root.traverse((child) => {
    if (!(child as THREE.Mesh).isMesh) return;
    const mesh = child as THREE.Mesh;
    const pos = mesh.geometry?.attributes?.position;
    if (!pos || pos.count === 0) return;
    if (!mesh.userData.originalMaterial) {
      mesh.userData.originalMaterial = mesh.material;
    }
    if (!mesh.userData.originalColorAttr && mesh.geometry.attributes.color) {
      mesh.userData.originalColorAttr = mesh.geometry.attributes.color;
    }
    meshEntries.push({ mesh, count: pos.count, offset: totalVerts });
    totalVerts += pos.count;
  });

  const allPositions = new Float32Array(totalVerts * 3);
  const allNormals = new Float32Array(totalVerts * 3);

  for (const { mesh, count, offset } of meshEntries) {
    const geo = mesh.geometry;
    const posAttr = geo.attributes.position;
    const normAttr = geo.attributes.normal;
    // Extract in root-local body space (independent of aircraftGroup AoA rotation)
    _hmRelMat.multiplyMatrices(_hmRootInv, mesh.matrixWorld);
    _hmNormalMatrix.getNormalMatrix(_hmRelMat);
    const m = _hmNormalMatrix.elements;
    const m00 = m[0], m01 = m[3], m02 = m[6];
    const m10 = m[1], m11 = m[4], m12 = m[7];
    const m20 = m[2], m21 = m[5], m22 = m[8];

    for (let i = 0; i < count; i++) {
      const dst = (offset + i) * 3;
      _hmPosTmp
        .set(posAttr.getX(i), posAttr.getY(i), posAttr.getZ(i))
        .applyMatrix4(_hmRelMat);
      allPositions[dst] = _hmPosTmp.x;
      allPositions[dst + 1] = _hmPosTmp.y;
      allPositions[dst + 2] = _hmPosTmp.z;

      const lnx = normAttr ? normAttr.getX(i) : 0;
      const lny = normAttr ? normAttr.getY(i) : 1;
      const lnz = normAttr ? normAttr.getZ(i) : 0;
      _hmWorldNormal.set(
        m00 * lnx + m01 * lny + m02 * lnz,
        m10 * lnx + m11 * lny + m12 * lnz,
        m20 * lnx + m21 * lny + m22 * lnz
      );
      const nLen = _hmWorldNormal.length();
      if (nLen > 1e-6) {
        allNormals[dst] = _hmWorldNormal.x / nLen;
        allNormals[dst + 1] = _hmWorldNormal.y / nLen;
        allNormals[dst + 2] = _hmWorldNormal.z / nLen;
      } else {
        allNormals[dst] = 0;
        allNormals[dst + 1] = 1;
        allNormals[dst + 2] = 0;
      }
    }
  }

  let seq = heatmapRootIdMap.get(root);
  if (!seq) {
    seq = heatmapRootSeq++;
    heatmapRootIdMap.set(root, seq);
  }
  const cache: HeatmapRootCache = {
    meshKey: `${modelType}:${seq}:${totalVerts}`,
    totalVerts,
    meshEntries,
    allPositions,
    allNormals,
    lastResultKey: null,
    hasComputedColors: false,
  };
  heatmapRootCache.set(root, cache);
  return cache;
}

function ensureMeshCfdColorAttr(mesh: THREE.Mesh, count: number): THREE.BufferAttribute {
  let cfdAttr = mesh.userData.cfdColorAttr as THREE.BufferAttribute | undefined;
  if (!cfdAttr || cfdAttr.count !== count) {
    const arr = new Uint8Array(count * 3);
    // Neutral emerald baseline (Cp ~ 0) so immediate switch never flashes black
    for (let i = 0; i < count; i++) {
      arr[i * 3] = 52;
      arr[i * 3 + 1] = 211;
      arr[i * 3 + 2] = 153;
    }
    cfdAttr = new THREE.BufferAttribute(arr, 3, true);
    mesh.userData.cfdColorAttr = cfdAttr;
  }
  return cfdAttr;
}

export function applySharedMaterialMode(
  root: THREE.Group,
  material: THREE.Material
): void {
  root.traverse((child) => {
    if (!(child as THREE.Mesh).isMesh) return;
    const mesh = child as THREE.Mesh;
    if (!mesh.userData.originalMaterial) {
      mesh.userData.originalMaterial = mesh.material;
    }
    if (mesh.userData.originalColorAttr && mesh.geometry.attributes.color !== mesh.userData.originalColorAttr) {
      mesh.geometry.setAttribute('color', mesh.userData.originalColorAttr as THREE.BufferAttribute);
    }
    mesh.material = material;
  });
}

/**
 * Computes CFD Pressure Heatmap vertex colors via server-side `/api/cfd/3d/surface-heatmap`
 * using cached body-space geometry and compact AFH8 Uint8 buffers for instant mode switches.
 */
export async function applyRemoteCfdPressureHeatmap(
  root: THREE.Group,
  metaWithoutVerts: Omit<SurfaceHeatmapMeta, 'vertexCount'>,
  signal?: AbortSignal,
  sharedHeatmapMat?: THREE.Material
): Promise<void> {
  const cache = getOrBuildHeatmapRootCache(root, metaWithoutVerts.modelType);
  if (cache.totalVerts === 0 || signal?.aborted) return;

  // Apply heatmap material immediately (0ms visual switch) using cached or neutral colors
  for (const { mesh, count } of cache.meshEntries) {
    const cfdAttr = ensureMeshCfdColorAttr(mesh, count);
    if (mesh.geometry.attributes.color !== cfdAttr) {
      mesh.geometry.setAttribute('color', cfdAttr);
    }
    if (sharedHeatmapMat) {
      mesh.material = sharedHeatmapMat;
    } else {
      if (!mesh.userData.heatmapMaterial) {
        mesh.userData.heatmapMaterial = createSharedHeatmapMaterial();
      }
      mesh.material = mesh.userData.heatmapMaterial as THREE.Material;
    }
  }

  const desiredKey = [
    metaWithoutVerts.modelType,
    metaWithoutVerts.aoaDeg.toFixed(2),
    metaWithoutVerts.cl.toFixed(3),
    metaWithoutVerts.mach.toFixed(2),
    (metaWithoutVerts.flapsDeg ?? 0).toFixed(1),
    metaWithoutVerts.isStalled ? '1' : '0',
  ].join('|');

  if (cache.hasComputedColors && cache.lastResultKey === desiredKey) {
    return;
  }

  const res = await computeSurfaceHeatmapRemoteFast(
    {
      ...metaWithoutVerts,
      vertexCount: cache.totalVerts,
      meshKey: cache.meshKey,
    },
    cache.allPositions,
    cache.allNormals,
    signal
  );

  if (signal?.aborted) return;

  for (const { mesh, count, offset } of cache.meshEntries) {
    const geo = mesh.geometry;
    const cfdAttr = ensureMeshCfdColorAttr(mesh, count);
    if (res.format === 'u8') {
      const dstArr = cfdAttr.array as Uint8Array;
      const srcSlice = (res.data as Uint8Array).subarray(offset * 3, (offset + count) * 3);
      dstArr.set(srcSlice);
    } else {
      const dstArr = cfdAttr.array as Uint8Array;
      const srcF32 = res.data as Float32Array;
      const start = offset * 3;
      for (let i = 0; i < count * 3; i++) {
        dstArr[i] = Math.max(0, Math.min(255, Math.round(srcF32[start + i] * 255)));
      }
    }
    cfdAttr.needsUpdate = true;
    if (geo.attributes.color !== cfdAttr) {
      geo.setAttribute('color', cfdAttr);
    }
  }
  cache.lastResultKey = desiredKey;
  cache.hasComputedColors = true;
}

/**
 * Builds a Three.js Group from a server-generated ProceduralMeshResponse DTO.
 */
export function buildThreeGroupFromProceduralMesh(
  meshData: ProceduralMeshResponse,
  modelType: AircraftModelType
): THREE.Group {
  const group = new THREE.Group();
  group.name = `Procedural_${modelType}_Group`;

  const positions: number[] = [];
  const colors: number[] = [];
  const colorTmp = new THREE.Color();

  for (const face of meshData.faces) {
    if (!face.indices || face.indices.length < 3) continue;
    colorTmp.set(face.baseColor || '#64748b');

    for (let i = 1; i < face.indices.length - 1; i++) {
      const idx0 = face.indices[0];
      const idx1 = face.indices[i];
      const idx2 = face.indices[i + 1];
      const v0 = meshData.vertices[idx0];
      const v1 = meshData.vertices[idx1];
      const v2 = meshData.vertices[idx2];
      if (!v0 || !v1 || !v2) continue;

      positions.push(v0.x, v0.y, v0.z, v1.x, v1.y, v1.z, v2.x, v2.y, v2.z);
      colors.push(
        colorTmp.r,
        colorTmp.g,
        colorTmp.b,
        colorTmp.r,
        colorTmp.g,
        colorTmp.b,
        colorTmp.r,
        colorTmp.g,
        colorTmp.b
      );
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  geo.computeBoundingBox();
  geo.computeBoundingSphere();

  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.38,
    metalness: 0.45,
    side: THREE.DoubleSide,
  });

  const mesh = new THREE.Mesh(geo, mat);
  mesh.userData.originalMaterial = mat;
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  group.add(mesh);

  if (modelType !== 'cylinder') {
    normalizeAircraftGroupToTunnel(group, 10.0, 0.35);
  }

  return group;
}

/**
 * Restores original PBR materials on the GLB mesh
 */
export function restoreOriginalGlbMaterials(root: THREE.Group): void {
  root.traverse((child) => {
    if ((child as THREE.Mesh).isMesh) {
      const mesh = child as THREE.Mesh;
      if (
        mesh.userData.originalColorAttr &&
        mesh.geometry.attributes.color !== mesh.userData.originalColorAttr
      ) {
        mesh.geometry.setAttribute('color', mesh.userData.originalColorAttr as THREE.BufferAttribute);
      }
      if (mesh.userData.originalMaterial) {
        mesh.material = mesh.userData.originalMaterial;
      }
    }
  });
}

/**
 * Applies wireframe shading without mutating original PBR materials
 */
export function applyWireframeShading(
  root: THREE.Group,
  enabled: boolean,
  sharedWireMat?: THREE.Material
): void {
  if (!enabled) {
    restoreOriginalGlbMaterials(root);
    return;
  }
  if (sharedWireMat) {
    applySharedMaterialMode(root, sharedWireMat);
    return;
  }
  root.traverse((child) => {
    if ((child as THREE.Mesh).isMesh) {
      const mesh = child as THREE.Mesh;
      if (!mesh.userData.originalMaterial) {
        mesh.userData.originalMaterial = mesh.material;
      }
      if (!mesh.userData.wireframeMaterial) {
        mesh.userData.wireframeMaterial = new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          wireframe: true,
          transparent: true,
          opacity: 0.78,
        });
      }
      mesh.material = mesh.userData.wireframeMaterial as THREE.Material;
    }
  });
}

const configureArrowOverlay = (arrow: THREE.ArrowHelper, renderOrder: number) => {
  const lineMat = arrow.line.material as THREE.LineBasicMaterial;
  const coneMat = arrow.cone.material as THREE.MeshBasicMaterial;
  lineMat.transparent = true;
  lineMat.opacity = 0.92;
  lineMat.depthTest = false;
  coneMat.transparent = true;
  coneMat.opacity = 0.94;
  coneMat.depthTest = false;
  arrow.renderOrder = renderOrder;
};

export interface ForceVectorOptions {
  cl?: number;
  cd?: number;
}

/**
 * Creates 3D Force Vectors (Lift, Drag, Resultant, Center of Pressure)
 */
export function createAeroForceVectorsGroup(): THREE.Group {
  const group = new THREE.Group();
  group.name = 'AeroForceVectors';

  // 1. Lift Vector (Emerald Green arrow, points +Y or -Y)
  const liftArrow = new THREE.ArrowHelper(
    new THREE.Vector3(0, 1, 0),
    new THREE.Vector3(0, 0, 0),
    3.5,
    0x10b981,
    0.58,
    0.34
  );
  liftArrow.name = 'liftArrow';
  configureArrowOverlay(liftArrow, 25);
  group.add(liftArrow);

  // 2. Drag Vector (Crimson Red arrow, points +X downstream)
  const dragArrow = new THREE.ArrowHelper(
    new THREE.Vector3(1, 0, 0),
    new THREE.Vector3(0, 0, 0),
    2.0,
    0xef4444,
    0.5,
    0.29
  );
  dragArrow.name = 'dragArrow';
  configureArrowOverlay(dragArrow, 25);
  group.add(dragArrow);

  // 3. Resultant Aerodynamic Force Vector (Azure Cyan arrow)
  const resultantArrow = new THREE.ArrowHelper(
    new THREE.Vector3(0.3, 0.95, 0).normalize(),
    new THREE.Vector3(0, 0, 0),
    4.0,
    0x00f0ff,
    0.6,
    0.35
  );
  resultantArrow.name = 'resultantArrow';
  configureArrowOverlay(resultantArrow, 26);
  group.add(resultantArrow);

  // 4. Center of Pressure (CP) Target Ring
  const cpRingGeo = new THREE.RingGeometry(0.28, 0.38, 32);
  cpRingGeo.rotateX(Math.PI / 2);
  const cpRingMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.9,
    depthTest: false,
  });
  const cpRing = new THREE.Mesh(cpRingGeo, cpRingMat);
  cpRing.name = 'cpRing';
  cpRing.renderOrder = 24;
  group.add(cpRing);

  return group;
}

/**
 * Updates 3D Force Vectors proportionally to live calculated force magnitudes (|L|, |D|, |R|).
 * Suppresses the Lift arrow completely when |L| < 0.05 kN (50 N) or |CL| < 0.002,
 * and inverts it downward (-Y) when L < 0.
 */
export function updateAeroForceVectors(
  group: THREE.Group,
  lift_N: number,
  drag_N: number,
  aoaDeg: number,
  visible = true,
  options?: ForceVectorOptions
): void {
  group.visible = visible;
  if (!visible) return;

  const liftArrow = group.getObjectByName('liftArrow') as THREE.ArrowHelper | undefined;
  const dragArrow = group.getObjectByName('dragArrow') as THREE.ArrowHelper | undefined;
  const resultantArrow = group.getObjectByName('resultantArrow') as THREE.ArrowHelper | undefined;
  const cpRing = group.getObjectByName('cpRing') as THREE.Mesh | undefined;

  const absLift = Math.abs(lift_N);
  const absDrag = Math.abs(drag_N);
  const clSmall = options?.cl !== undefined && Math.abs(options.cl) < 0.002;
  const isZeroLift = absLift < 50 || clSmall;

  const effectiveLift = isZeroLift ? 0 : lift_N;
  const absEffLift = Math.abs(effectiveLift);
  const effectiveDrag = absDrag < 1 ? 0 : absDrag;
  const resultantForce = Math.hypot(absEffLift, effectiveDrag);

  if (resultantForce < 1) {
    if (liftArrow) liftArrow.visible = false;
    if (dragArrow) dragArrow.visible = false;
    if (resultantArrow) resultantArrow.visible = false;
  } else {
    // Smoothly map |R| across micro airfoils (~0.2 kN) to heavy jets (~1500+ kN)
    // while strictly preserving vector triangle proportionality L : D : R.
    const totalVisualLen = Math.min(6.4, Math.max(0.45, 1.15 * Math.pow(resultantForce / 1000, 0.23)));
    const scale = totalVisualLen / resultantForce;
    const liftMagnitude = absEffLift * scale;
    const dragMagnitude = effectiveDrag * scale;
    const liftSign = effectiveLift >= 0 ? 1 : -1;

    if (liftArrow) {
      if (isZeroLift || liftMagnitude < 0.04) {
        liftArrow.visible = false;
      } else {
        liftArrow.visible = true;
        const headLen = Math.min(0.58, liftMagnitude * 0.34);
        const headWid = headLen * 0.58;
        liftArrow.setDirection(new THREE.Vector3(0, liftSign, 0));
        liftArrow.setLength(liftMagnitude, headLen, headWid);
      }
    }

    if (dragArrow) {
      if (dragMagnitude < 0.04) {
        dragArrow.visible = false;
      } else {
        dragArrow.visible = true;
        const headLen = Math.min(0.5, dragMagnitude * 0.36);
        const headWid = headLen * 0.58;
        dragArrow.setDirection(new THREE.Vector3(1, 0, 0));
        dragArrow.setLength(dragMagnitude, headLen, headWid);
      }
    }

    if (resultantArrow) {
      // When Lift is zero, Resultant equals Drag (avoid overlapping dragArrow)
      if (isZeroLift || liftMagnitude < 0.04) {
        resultantArrow.visible = false;
      } else {
        resultantArrow.visible = true;
        const resultantDir = new THREE.Vector3(dragMagnitude, liftMagnitude * liftSign, 0).normalize();
        const resultantLen = Math.hypot(liftMagnitude, dragMagnitude);
        const headLen = Math.min(0.6, resultantLen * 0.34);
        const headWid = headLen * 0.58;
        resultantArrow.setDirection(resultantDir);
        resultantArrow.setLength(resultantLen, headLen, headWid);
      }
    }
  }

  if (cpRing) {
    // Dynamic Center of Pressure shifts forward with increasing AoA
    const cpShiftX = -0.5 - (aoaDeg * 0.04);
    cpRing.position.set(cpShiftX, 0, 0);
  }
}

