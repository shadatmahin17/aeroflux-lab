import React, { useRef, useState } from 'react';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import {
  AeroCalibration,
  BoundingBoxDims,
  computeOrientationMatrixArray,
  formatModelClassLabel,
  sanitizeCalibration,
} from '../lib/calibration';
import {
  deleteSharedGlbModel,
  downloadSharedGlbBuffer,
  ensureUserProfile,
  updateSharedGlbModelCalibration,
  uploadSharedGlbModel,
  type SharedGlbModelDoc,
} from '../lib/airfoilRepository.ts';
import { sanitizeDownloadFilename } from '../lib/security.ts';
import { useSupabase } from './SupabaseProvider.tsx';
import { useToast } from './PopupToast.tsx';
import {
  UploadSimple,
  ArrowsLeftRight,
  ArrowsClockwise,
  ArrowCounterClockwise,
  ArrowClockwise,
  Cube,
  SpinnerGap,
  CloudCheck,
  DownloadSimple,
  Trash,
  Globe,
} from '@phosphor-icons/react';
import {
  normalizeAircraftGroupToTunnel,
  optimizeUploadedThreeGroup,
  type OptimizedGroupStats,
} from '../utils/aircraftGlbModels';
import type {
  MeshPcaAnalysis,
  MeshValidationReportDto,
} from '../shared/cfdContracts';
import {
  analyzeGlbMesh,
  CfdApiError,
  reanalyzeGlbMesh,
} from '../services/cfd3dClient';

export type { MeshPcaAnalysis };

export const MAX_GLB_FILE_BYTES = 50 * 1024 * 1024; // 50 MB
export const TUNNEL_CUSTOM_GLB_BASE_SCALE = 10.0;

export type GlbUploadPhase =
  | 'idle'
  | 'loading'
  | 'analyzing'
  | 'ready'
  | 'error';

export interface CustomGlbAsset {
  cloudId?: string;
  storagePath?: string;
  storageUrl?: string;
  uploaderUid?: string;
  geometryHash?: string;
  rawBuffer?: ArrayBuffer;
  fileName: string;
  fileSizeBytes: number;
  unitGroup: THREE.Group; // Centered at origin, longest side = 1.0 unit, original axes
  bounds: BoundingBoxDims; // Normalized unit bounds in original axes
  calibration: AeroCalibration;
  pca?: MeshPcaAnalysis;
  meshStats?: OptimizedGroupStats;
  meshValidation?: MeshValidationReportDto;
  fallbackUsed: boolean;
  fallbackReason?: string;
}

interface GlbUploaderProps {
  activeAsset: CustomGlbAsset | null;
  isCustomActive: boolean;
  flipNose: boolean;
  yawDeg?: number;
  localAssets?: CustomGlbAsset[];
  onAssetReady: (asset: CustomGlbAsset) => void;
  onSelectLocalAsset?: (asset: CustomGlbAsset) => void;
  onCloudAssetLinked?: (fileName: string, doc: SharedGlbModelDoc) => void;
  onCalibrationUpdated: (
    calibration: AeroCalibration,
    fallbackUsed: boolean,
    reason?: string,
    pca?: MeshPcaAnalysis
  ) => void;
  onFlipNose: () => void;
  onRotateYaw90?: () => void;
  onResetDefault: () => void;
}

/**
 * Clones the unit-normalized GLB scene, rotates it so upAxis -> +Y and noseAxis -> -X
 * (plus optional 180-deg flipNose and 90-deg incremental yawDeg), and uniformly normalizes
 * the wrapper to canonical wind-tunnel space (maxDim = 10.0, aerodynamic center at origin).
 */
export function buildOrientedCustomGlbRoot(
  asset: CustomGlbAsset,
  flipNose: boolean,
  yawDeg = 0
): { root: THREE.Group; orientedBounds: BoundingBoxDims } {
  const wrapper = new THREE.Group();
  wrapper.name = 'Custom_GLB_Wrapper';

  const clonedUnit = asset.unitGroup.clone(true);

  // Re-attach originalMaterial references & clone materials safely so shading modes never mutate the pristine cache
  clonedUnit.traverse((child) => {
    if ((child as THREE.Mesh).isMesh) {
      const mesh = child as THREE.Mesh;
      if (Array.isArray(mesh.material)) {
        mesh.material = mesh.material.map((m) => m.clone());
      } else if (mesh.material) {
        mesh.material = mesh.material.clone();
      }
      mesh.userData.originalMaterial = mesh.material;
    }
  });

  const orientedUnit = new THREE.Group();
  orientedUnit.name = 'Custom_GLB_Oriented_Unit';
  const matArray = computeOrientationMatrixArray(
    asset.calibration.noseAxis,
    asset.calibration.upAxis,
    flipNose
  );
  const rotMatrix = new THREE.Matrix4().fromArray(matArray);
  orientedUnit.quaternion.setFromRotationMatrix(rotMatrix);
  orientedUnit.add(clonedUnit);

  const yawGroup = new THREE.Group();
  yawGroup.name = 'Custom_GLB_Yaw_Group';
  yawGroup.rotation.y = (yawDeg * Math.PI) / 180;
  yawGroup.add(orientedUnit);

  wrapper.add(yawGroup);
  const normalized = normalizeAircraftGroupToTunnel(wrapper, TUNNEL_CUSTOM_GLB_BASE_SCALE, 0.35);

  return {
    root: wrapper,
    orientedBounds: {
      x: Number((normalized.size.x || 1).toFixed(3)),
      y: Number((normalized.size.y || 0.3).toFixed(3)),
      z: Number((normalized.size.z || 0.6).toFixed(3)),
    },
  };
}

export async function parseGlbBuffer(buffer: ArrayBuffer): Promise<{
  unitGroup: THREE.Group;
  bounds: BoundingBoxDims;
  meshStats: OptimizedGroupStats;
}> {
  if (buffer.byteLength < 12) {
    throw new Error('File is too small to be a valid .glb model.');
  }

  // Verify binary glTF magic header ("glTF" = 0x46546C67)
  const magic = new DataView(buffer).getUint32(0, true);
  if (magic !== 0x46546c67) {
    throw new Error('Invalid .glb binary header. Please select a valid binary glTF (.glb) file.');
  }

  const manager = new THREE.LoadingManager();
  manager.setURLModifier((url) => {
    const trimmed = (url || '').trim();
    if (trimmed.startsWith('blob:')) return trimmed;
    if (/^data:image\/(png|jpeg|jpg|webp|gif);base64,/i.test(trimmed)) return trimmed;
    // Block external http/https/svg/script resource fetches embedded inside untrusted .glb JSON chunks
    return 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7';
  });

  const loader = new GLTFLoader(manager);
  loader.setMeshoptDecoder(MeshoptDecoder);

  const gltf = await new Promise<{ scene: THREE.Group }>((resolve, reject) => {
    loader.parse(buffer, '', (result) => resolve(result), (err) => reject(err));
  });

  const rawScene = gltf.scene;
  rawScene.updateMatrixWorld(true);

  const meshStats = optimizeUploadedThreeGroup(rawScene);
  if (meshStats.meshCount === 0) {
    throw new Error('No 3D mesh geometry found inside this .glb file.');
  }

  rawScene.traverse((child) => {
    if ((child as THREE.Mesh).isMesh) {
      const mesh = child as THREE.Mesh;
      if (!mesh.material) {
        mesh.material = new THREE.MeshStandardMaterial({
          color: 0x94a3b8,
          roughness: 0.4,
          metalness: 0.35,
        });
      }
    }
  });

  const box = new THREE.Box3().setFromObject(rawScene);
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);

  const longest = Math.max(size.x, size.y, size.z);
  if (!Number.isFinite(longest) || longest <= 1e-6) {
    throw new Error('Model bounding box is degenerate.');
  }

  const normScale = 1.0 / longest;

  // Center at origin and normalize so longest side = 1.0 unit
  rawScene.position.sub(center);

  const unitGroup = new THREE.Group();
  unitGroup.name = 'Custom_GLB_Unit_Group';
  const scaler = new THREE.Group();
  scaler.scale.setScalar(normScale);
  scaler.add(rawScene);
  unitGroup.add(scaler);
  unitGroup.updateMatrixWorld(true);

  const normBounds: BoundingBoxDims = {
    x: Number((size.x * normScale).toFixed(4)),
    y: Number((size.y * normScale).toFixed(4)),
    z: Number((size.z * normScale).toFixed(4)),
  };

  return { unitGroup, bounds: normBounds, meshStats };
}

export async function buildCustomGlbAssetFromDoc(doc: SharedGlbModelDoc): Promise<CustomGlbAsset> {
  const buffer = await downloadSharedGlbBuffer(doc);
  const [parsed, analysis] = await Promise.all([
    parseGlbBuffer(buffer),
    analyzeGlbMesh(buffer, doc.filename),
  ]);
  const calibration = doc.calibration ? sanitizeCalibration(doc.calibration) : analysis.calibration;
  const resolvedBounds = doc.bounds || analysis.bounds || parsed.bounds;
  return {
    cloudId: doc.id,
    storagePath: doc.storagePath,
    storageUrl: doc.storageUrl,
    uploaderUid: doc.uploaderUid,
    geometryHash: analysis.geometryHash,
    rawBuffer: buffer,
    fileName: doc.filename,
    fileSizeBytes: doc.fileSizeBytes || buffer.byteLength,
    unitGroup: parsed.unitGroup,
    bounds: resolvedBounds,
    calibration,
    pca: analysis.pca,
    meshStats: parsed.meshStats,
    meshValidation: analysis.validation,
    fallbackUsed: false,
  };
}

export const GlbUploader: React.FC<GlbUploaderProps> = ({
  activeAsset,
  isCustomActive,
  flipNose,
  yawDeg = 0,
  localAssets = [],
  onAssetReady,
  onSelectLocalAsset,
  onCloudAssetLinked,
  onCalibrationUpdated,
  onFlipNose,
  onRotateYaw90,
  onResetDefault,
}) => {
  const { user, sharedAirfoils, sharedGlbModels, glbCloudError, isSupabaseReady } = useSupabase();
  const { notify } = useToast();
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [phase, setPhase] = useState<GlbUploadPhase>(() =>
    activeAsset ? 'ready' : 'idle'
  );
  const [errorText, setErrorText] = useState<string | null>(null);
  const [savingCloud, setSavingCloud] = useState(false);
  const [cloudSaveError, setCloudSaveError] = useState<string | null>(null);
  const [loadingDocId, setLoadingDocId] = useState<string | null>(null);
  const [deletingDocId, setDeletingDocId] = useState<string | null>(null);
  const [isDragActive, setIsDragActive] = useState(false);
  const [batchProgress, setBatchProgress] = useState<string | null>(null);

  const isBusy = phase === 'loading' || phase === 'analyzing' || loadingDocId !== null;

  const triggerBlobDownload = (blob: Blob, filename: string) => {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = sanitizeDownloadFilename(filename, 'model.glb');
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handleProcessFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList);
    if (files.length === 0) return;

    setErrorText(null);
    setCloudSaveError(null);

    const validFiles = files.filter((f) => f.name.toLowerCase().endsWith('.glb'));
    if (validFiles.length === 0) {
      setPhase('error');
      setErrorText('Only binary .glb files are supported.');
      return;
    }

    let loadedCount = 0;
    for (let idx = 0; idx < validFiles.length; idx++) {
      const file = validFiles[idx];
      if (validFiles.length > 1) {
        setBatchProgress(`Optimizing ${idx + 1}/${validFiles.length}: ${file.name}`);
      }

      if (file.size > MAX_GLB_FILE_BYTES) {
        setPhase('error');
        setErrorText(`"${file.name}" exceeds the 50 MB size limit.`);
        continue;
      }

      try {
        const buffer = await file.arrayBuffer();
        setPhase('loading');
        const parsed = await parseGlbBuffer(buffer);

        setPhase('analyzing');
        const analysis = await analyzeGlbMesh(buffer, file.name);

        const asset: CustomGlbAsset = {
          geometryHash: analysis.geometryHash,
          rawBuffer: buffer,
          fileName: file.name,
          fileSizeBytes: file.size,
          unitGroup: parsed.unitGroup,
          bounds: analysis.bounds || parsed.bounds,
          calibration: analysis.calibration,
          pca: analysis.pca,
          meshStats: parsed.meshStats,
          meshValidation: analysis.validation,
          fallbackUsed: false,
        };

        setPhase('ready');
        onAssetReady(asset);
        loadedCount++;

        if (isSupabaseReady) {
          setSavingCloud(true);
          try {
            const baseName = file.name.replace(/\.glb$/i, '') || 'Custom 3D Model';
            const savedDoc = await uploadSharedGlbModel({
              file,
              name: baseName,
              filename: file.name,
              fileSizeBytes: file.size,
              calibration: asset.calibration,
              bounds: asset.bounds,
              uploaderName: user?.displayName || 'Community',
            });
            onCloudAssetLinked?.(file.name, savedDoc);
            if (user && !user.uid.startsWith('local:')) {
              const myFoilCount = sharedAirfoils.filter((a) => a.uploaderUid === user.uid).length;
              const myGlbCount = sharedGlbModels.filter((m) => m.uploaderUid === user.uid).length + 1;
              void ensureUserProfile({ totalUploads: myFoilCount + myGlbCount }).catch(() => {});
            }
            if (validFiles.length === 1) {
              notify(`Saved 3D model "${file.name}".`);
            }
          } catch (saveErr) {
            const msg = saveErr instanceof Error ? saveErr.message : 'Could not save 3D model.';
            setCloudSaveError(msg);
            notify(`Loaded "${file.name}" locally; cloud save failed.`, 'error');
          } finally {
            setSavingCloud(false);
          }
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : `Failed to load ${file.name}.`;
        setPhase('error');
        setErrorText(msg);
      }
    }

    setBatchProgress(null);
    if (validFiles.length > 1 && loadedCount > 0) {
      notify(`Loaded and optimized ${loadedCount} 3D model${loadedCount > 1 ? 's' : ''}.`);
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files ? Array.from(e.target.files) : [];
    e.target.value = '';
    if (files.length === 0) return;
    await handleProcessFiles(files);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragActive(false);
    if (isBusy) return;
    if (e.dataTransfer?.files?.length) {
      void handleProcessFiles(e.dataTransfer.files);
    }
  };

  const handleLoadSavedModel = async (doc: SharedGlbModelDoc) => {
    if (isBusy) return;
    setErrorText(null);
    setCloudSaveError(null);
    setLoadingDocId(doc.id);
    setPhase('loading');
    try {
      const asset = await buildCustomGlbAssetFromDoc(doc);
      setPhase('ready');
      onAssetReady(asset);
      notify(`Loaded "${doc.filename}".`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to load saved 3D model.';
      setPhase('error');
      setErrorText(msg);
    } finally {
      setLoadingDocId(null);
    }
  };

  const handleDownloadSavedModel = async (doc: SharedGlbModelDoc) => {
    try {
      const buffer = await downloadSharedGlbBuffer(doc);
      triggerBlobDownload(new Blob([buffer], { type: 'model/gltf-binary' }), doc.filename);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Could not download 3D model.';
      setCloudSaveError(msg);
    }
  };

  const handleDeleteSavedModel = async (doc: SharedGlbModelDoc) => {
    if (deletingDocId) return;
    setDeletingDocId(doc.id);
    setCloudSaveError(null);
    try {
      await deleteSharedGlbModel(doc.id, doc.uploaderUid, doc.storagePath);
      notify(`Removed "${doc.name}".`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Could not delete 3D model.';
      setCloudSaveError(msg);
    } finally {
      setDeletingDocId(null);
    }
  };

  const handleReanalyze = async () => {
    if (!activeAsset || isBusy) return;
    setErrorText(null);
    setPhase('analyzing');

    try {
      let analysis;
      if (activeAsset.geometryHash) {
        try {
          analysis = await reanalyzeGlbMesh({
            geometryHash: activeAsset.geometryHash,
            fileName: activeAsset.fileName,
            noseAxis: activeAsset.calibration.noseAxis,
            upAxis: activeAsset.calibration.upAxis,
            flipNose,
            yawDeg,
          });
        } catch (err) {
          if (err instanceof CfdApiError && err.status === 404 && activeAsset.rawBuffer) {
            analysis = await analyzeGlbMesh(activeAsset.rawBuffer, activeAsset.fileName);
          } else {
            throw err;
          }
        }
      } else if (activeAsset.rawBuffer) {
        analysis = await analyzeGlbMesh(activeAsset.rawBuffer, activeAsset.fileName);
      } else {
        throw new Error('Original .glb geometry buffer unavailable; please re-upload the model.');
      }

      activeAsset.geometryHash = analysis.geometryHash;
      activeAsset.meshValidation = analysis.validation;
      setPhase('ready');
      onCalibrationUpdated(analysis.calibration, false, undefined, analysis.pca);

      if (isSupabaseReady && activeAsset.cloudId) {
        void updateSharedGlbModelCalibration(activeAsset.cloudId, analysis.calibration).catch(() => {});
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Server 3D geometry re-analysis failed.';
      setPhase('error');
      setErrorText(msg);
    }
  };

  const statusText = (() => {
    if (batchProgress) return batchProgress;
    if (phase === 'loading') return loadingDocId ? 'Downloading model…' : 'Optimizing & loading mesh…';
    if (phase === 'analyzing') return 'Calibrating geometry…';
    if (phase === 'error') return errorText || 'Upload failed';
    if (savingCloud) return 'Saving model…';
    if (activeAsset && isCustomActive) {
      return `Ready (${formatModelClassLabel(activeAsset.calibration.modelClass)})`;
    }
    return 'Drop 1+ .glb files or browse (max 50 MB each)';
  })();

  const formatBytes = (bytes: number) => {
    if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  };

  const formatTris = (tris: number) => {
    if (tris >= 1_000_000) return `${(tris / 1_000_000).toFixed(1)}M`;
    if (tris >= 1_000) return `${(tris / 1_000).toFixed(1)}k`;
    return `${tris}`;
  };

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        if (!isBusy) setIsDragActive(true);
      }}
      onDragLeave={(e) => {
        e.preventDefault();
        setIsDragActive(false);
      }}
      onDrop={handleDrop}
      className={`p-3 rounded-xl border transition-colors flex flex-col gap-2.5 ${
        isDragActive
          ? 'bg-[#1769AA]/10 border-[#1769AA] ring-2 ring-[#1769AA]/25'
          : 'bg-[var(--bg)] border-[var(--border)]'
      }`}
    >
      <input
        ref={inputRef}
        type="file"
        accept=".glb"
        multiple
        onChange={handleFileChange}
        className="hidden"
        aria-label="Upload custom .glb 3D models"
      />

      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <div className="w-7 h-7 rounded-[9px] bg-gradient-to-br from-[#1769AA]/16 via-[#1769AA]/10 to-[#0EA5E9]/18 ring-1 ring-[#1769AA]/20 flex items-center justify-center text-[#1769AA] shrink-0">
            <Cube weight="duotone" className="w-4 h-4" />
          </div>
          <div className="min-w-0">
            <div className="text-[11px] font-bold text-[#161A1D] truncate">
              Custom 3D Models (.glb)
            </div>
            <div
              className={`text-[10px] font-mono truncate flex items-center gap-1 ${
                phase === 'error'
                  ? 'text-red-600 font-semibold'
                  : isBusy || savingCloud
                    ? 'text-[#1769AA] font-semibold'
                    : activeAsset && isCustomActive
                      ? 'text-emerald-700 font-semibold'
                      : 'text-[#5C6670]'
              }`}
            >
              {(isBusy || savingCloud) && <SpinnerGap className="w-3 h-3 animate-spin shrink-0" />}
              <span className="truncate">{statusText}</span>
            </div>
          </div>
        </div>

        <button
          type="button"
          disabled={isBusy}
          onClick={() => inputRef.current?.click()}
          className="px-2.5 py-1.5 rounded-lg bg-[#1769AA] hover:bg-[#145a92] disabled:opacity-60 text-white font-semibold text-[11px] transition-colors flex items-center gap-1.5 shadow-sm shrink-0 cursor-pointer"
        >
          <UploadSimple weight="bold" className="w-3.5 h-3.5" />
          <span>Upload .glb</span>
        </button>
      </div>

      {(cloudSaveError || (glbCloudError && sharedGlbModels.length === 0)) && (
        <div className="text-[10px] text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-2.5 py-1.5 leading-snug">
          {cloudSaveError || glbCloudError}
        </div>
      )}

      {activeAsset && isCustomActive && (
        <div className="flex flex-col gap-2 pt-2 border-t border-[var(--border)]">
          <div className="flex items-center justify-between gap-2 text-[10px] font-mono text-[#5C6670]">
            <span className="truncate font-semibold text-[#161A1D] flex items-center gap-1" title={activeAsset.fileName}>
              {activeAsset.cloudId && (
                <CloudCheck weight="duotone" className="w-3.5 h-3.5 text-emerald-700 shrink-0" />
              )}
              <span className="truncate">
                {activeAsset.fileName} · {formatBytes(activeAsset.fileSizeBytes)}
              </span>
            </span>
            <span className="shrink-0">
              Nose {flipNose ? 'Flipped' : activeAsset.calibration.noseAxis}
              {yawDeg ? ` (+${yawDeg}°)` : ''} · Up {activeAsset.calibration.upAxis}
            </span>
          </div>

          {activeAsset.meshStats && (
            <div className="flex flex-wrap items-center gap-1.5 text-[9.5px] font-mono tabular-nums text-[#5C6670]">
              <span className="px-1.5 py-0.5 rounded bg-[var(--surface)] border border-[var(--border)]">
                {activeAsset.meshStats.meshCount} meshes
              </span>
              <span className="px-1.5 py-0.5 rounded bg-[var(--surface)] border border-[var(--border)]">
                {formatTris(activeAsset.meshStats.triangleCount)} tris
              </span>
              {activeAsset.meshStats.optimizedTextures > 0 && (
                <span className="px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200">
                  {activeAsset.meshStats.optimizedTextures} tex optimized
                </span>
              )}
            </div>
          )}

          {activeAsset.pca && (
            <p className="text-[10px] text-[#5C6670] font-mono leading-snug">
              {activeAsset.pca.note}
            </p>
          )}

          {activeAsset.meshValidation && activeAsset.meshValidation.warnings.length > 0 && (
            <div className="px-2 py-1.5 rounded-lg bg-amber-50 border border-amber-200 text-[9.5px] font-mono text-amber-900 leading-snug">
              {activeAsset.meshValidation.warnings[0]}
            </div>
          )}

          <div className="grid grid-cols-3 gap-1.5">
            <button
              type="button"
              disabled={isBusy}
              onClick={onFlipNose}
              className={`py-1.5 px-1.5 rounded-lg text-[10px] font-semibold border transition-colors flex items-center justify-center gap-1 cursor-pointer ${
                flipNose
                  ? 'bg-[var(--accent-light)] text-[#1769AA] border-[#1769AA]/45'
                  : 'bg-[var(--surface)] text-[#161A1D] border-[var(--border)] hover:border-[#1769AA]'
              }`}
              title="Rotate 180 degrees around vertical axis if nose points backwards"
            >
              <ArrowsLeftRight weight="bold" className="w-3.5 h-3.5 shrink-0" />
              <span className="truncate">Flip 180°</span>
            </button>

            {onRotateYaw90 && (
              <button
                type="button"
                disabled={isBusy}
                onClick={onRotateYaw90}
                className={`py-1.5 px-1.5 rounded-lg text-[10px] font-semibold border transition-colors flex items-center justify-center gap-1 cursor-pointer ${
                  yawDeg % 360 !== 0
                    ? 'bg-[var(--accent-light)] text-[#1769AA] border-[#1769AA]/45'
                    : 'bg-[var(--surface)] text-[#161A1D] border-[var(--border)] hover:border-[#1769AA]'
                }`}
                title="Rotate 90 degrees clockwise around vertical axis to align model into freestream"
              >
                <ArrowClockwise weight="bold" className="w-3.5 h-3.5 shrink-0" />
                <span className="truncate">Yaw +90°</span>
              </button>
            )}

            <button
              type="button"
              disabled={isBusy}
              onClick={() => void handleReanalyze()}
              className="py-1.5 px-1.5 rounded-lg text-[10px] font-semibold bg-[var(--surface)] text-[#161A1D] border border-[var(--border)] hover:border-[#1769AA] disabled:opacity-60 transition-colors flex items-center justify-center gap-1 cursor-pointer"
              title="Re-run server-side 3D PCA and geometric aerodynamic calibration"
            >
              <ArrowsClockwise weight="bold" className={`w-3.5 h-3.5 shrink-0 ${phase === 'analyzing' ? 'animate-spin' : ''}`} />
              <span className="truncate">Re-fit</span>
            </button>
          </div>
          <button
            type="button"
            disabled={isBusy}
            onClick={onResetDefault}
            className="w-full py-1.5 px-2.5 rounded-lg text-[10.5px] font-semibold bg-[var(--surface)] text-[#5C6670] hover:text-red-700 border border-[var(--border)] hover:border-red-300 disabled:opacity-60 transition-colors flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <ArrowCounterClockwise weight="bold" className="w-3.5 h-3.5 shrink-0" />
            <span>Reset to default aircraft</span>
          </button>
        </div>
      )}

      {localAssets.length > 1 && onSelectLocalAsset && (
        <div className="flex flex-col gap-1.5 pt-2 border-t border-[var(--border)]">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[10.5px] font-bold text-[#161A1D]">
              Session Uploads ({localAssets.length})
            </span>
            <span className="text-[9.5px] font-mono text-[#5C6670]">Instant switch</span>
          </div>
          <div className="max-h-32 overflow-y-auto custom-scrollbar rounded-lg border border-[var(--border)] bg-[var(--surface)] divide-y divide-[var(--border)]">
            {localAssets.map((item) => {
              const isSelected = Boolean(
                isCustomActive &&
                  activeAsset?.fileName === item.fileName &&
                  activeAsset?.fileSizeBytes === item.fileSizeBytes
              );
              return (
                <button
                  key={`${item.fileName}-${item.fileSizeBytes}`}
                  type="button"
                  onClick={() => onSelectLocalAsset(item)}
                  className={`w-full px-2.5 py-1.5 text-left flex items-center justify-between gap-2 transition-colors cursor-pointer ${
                    isSelected ? 'bg-[var(--accent-light)]' : 'hover:bg-[var(--bg)]'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="text-[11px] font-bold text-[#161A1D] truncate">
                      {item.fileName}
                    </div>
                    <div className="text-[9.5px] font-mono tabular-nums text-[#5C6670] truncate">
                      {formatModelClassLabel(item.calibration.modelClass)} · {formatBytes(item.fileSizeBytes)}
                      {item.meshStats ? ` · ${formatTris(item.meshStats.triangleCount)} tris` : ''}
                    </div>
                  </div>
                  {isSelected && (
                    <span className="text-[9px] font-mono font-bold text-[#1769AA] shrink-0">ACTIVE</span>
                  )}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {(isSupabaseReady || sharedGlbModels.length > 0) && (
        <div className="flex flex-col gap-1.5 pt-2 border-t border-[var(--border)]">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1 text-[10.5px] font-bold text-[#161A1D]">
              <Globe weight="duotone" className="w-3.5 h-3.5 text-[#1769AA]" />
              <span>Saved 3D Models ({sharedGlbModels.length})</span>
            </span>
            <span className="text-[10px] font-mono text-[#5C6670]">Auto-saved</span>
          </div>

          {sharedGlbModels.length === 0 ? (
            <div className="text-[10px] text-[#5C6670] px-2.5 py-2 rounded-lg border border-[var(--border)] bg-[var(--surface)] text-center">
              Uploaded .glb models will appear here for one-click reload.
            </div>
          ) : (
            <div className="max-h-40 overflow-y-auto custom-scrollbar rounded-lg border border-[var(--border)] bg-[var(--surface)] divide-y divide-[var(--border)]">
              {sharedGlbModels.map((item) => {
                const isSelected = Boolean(isCustomActive && activeAsset?.cloudId === item.id);
                const isRowLoading = loadingDocId === item.id;
                const isRowDeleting = deletingDocId === item.id;
                const canDelete = Boolean(
                  user && !user.uid.startsWith('local:') && item.uploaderUid && item.uploaderUid === user.uid
                );

                return (
                  <div
                    key={item.id}
                    className={`px-2.5 py-1.5 flex items-center justify-between gap-1.5 transition-colors ${
                      isSelected ? 'bg-[var(--accent-light)]' : 'hover:bg-[var(--bg)]'
                    }`}
                  >
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => void handleLoadSavedModel(item)}
                      className="flex-1 min-w-0 text-left cursor-pointer disabled:opacity-60"
                    >
                      <div className="flex items-center gap-1.5 min-w-0">
                        {isRowLoading ? (
                          <SpinnerGap className="w-3 h-3 animate-spin text-[#1769AA] shrink-0" />
                        ) : (
                          <Cube
                            weight={isSelected ? 'fill' : 'duotone'}
                            className="w-3 h-3 text-[#1769AA] shrink-0"
                          />
                        )}
                        <span className="text-[11px] font-bold text-[#161A1D] truncate">
                          {item.name}
                        </span>
                      </div>
                      <div className="text-[9.5px] font-mono tabular-nums text-[#5C6670] truncate">
                        {formatModelClassLabel(item.modelClass)} · {formatBytes(item.fileSizeBytes)} · {item.uploaderName}
                      </div>
                    </button>

                    <div className="flex items-center gap-0.5 shrink-0">
                      <button
                        type="button"
                        onClick={() => void handleDownloadSavedModel(item)}
                        title={`Download ${item.filename}`}
                        aria-label={`Download ${item.name}`}
                        className="p-1 rounded text-[#5C6670] hover:text-[#1769AA] cursor-pointer"
                      >
                        <DownloadSimple weight="bold" className="w-3.5 h-3.5" />
                      </button>
                      {canDelete && (
                        <button
                          type="button"
                          disabled={isRowDeleting}
                          onClick={() => void handleDeleteSavedModel(item)}
                          title={`Delete ${item.name}`}
                          aria-label={`Delete ${item.name}`}
                          className="p-1 rounded text-[#5C6670] hover:text-red-600 disabled:opacity-50 cursor-pointer"
                        >
                          <Trash weight="bold" className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
