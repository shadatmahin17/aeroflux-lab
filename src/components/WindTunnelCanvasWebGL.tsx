import React, { useRef, useEffect, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { SimulationParams, AeroTelemetry } from '../types/aerodynamics';
import { AIRCRAFT_MODELS } from '../shared/aircraftCatalog';
import {
  loadGlbAircraftModel,
  GLB_MODEL_REGISTRY,
  applyRemoteCfdPressureHeatmap,
  buildThreeGroupFromProceduralMesh,
  restoreOriginalGlbMaterials,
  applyWireframeShading,
  applySharedMaterialMode,
  createSharedHeatmapMaterial,
  createSharedWireframeMaterial,
  createSharedXrayMaterial,
  createAeroForceVectorsGroup,
  updateAeroForceVectors,
  disposeThreeGroupResources,
} from '../utils/aircraftGlbModels';
import {
  type FlowField3DResult,
  type GridSampleOut,
  type ModelFlowProfile,
  type SmokeRakeSeed,
  sampleEulerianGrid,
  sampleEulerianSdfDist,
  stepParticleOnGridRK2,
} from '../shared/cfdContracts';
import { fetchFlowField3D, fetchProceduralMesh } from '../services/cfd3dClient';
import { AeroCalibration, formatModelClassLabel } from '../lib/calibration';
import { CustomGlbAsset, buildOrientedCustomGlbRoot } from './GlbUploader';
import { windTunnelAudio } from '../utils/audio';
import { createSafeWebGLRenderer } from '../utils/webglSupport';
import {
  Warning,
  SpeakerHigh,
  SpeakerSlash,
  Cube,
  Camera,
  ArrowsClockwise,
} from '@phosphor-icons/react';

interface WindTunnelCanvasWebGLProps {
  params: SimulationParams;
  onParamChange: <K extends keyof SimulationParams>(key: K, value: SimulationParams[K]) => void;
  telemetry: AeroTelemetry;
  telemetrySynced?: boolean;
  isPaused: boolean;
  onFallbackToCanvas?: () => void;
  onOpenModelInspector?: () => void;
  customGlbAsset?: CustomGlbAsset | null;
  customAirfoilCoords?: [number, number][] | null;
  onFlowProfileChange?: (profile: ModelFlowProfile) => void;
  onProcessingChange?: (busy: boolean, label: string) => void;
}

interface FilamentNode {
  x: number;
  y: number;
  z: number;
  speed: number;
  cp: number;
  vorticity: number;
  isSeparated: boolean;
}

interface UnsteadyFilamentState {
  seed: SmokeRakeSeed;
  nodes: FilamentNode[];
}

const MAX_FILAMENTS = 80;
const MAX_NODES_PER_FILAMENT = 160;
const MAX_SMOKE_VERTS = MAX_FILAMENTS * MAX_NODES_PER_FILAMENT * 2;
const MAX_SMOKE_INDICES = MAX_FILAMENTS * (MAX_NODES_PER_FILAMENT - 1) * 6;
const MAX_PIV_PARTICLES = 1200;

// Pre-allocated scratch helpers for zero-GC 60fps animation loops & centripetal Catmull-Rom smoothing
const _scratchPos = { x: 0, y: 0, z: 0 };
const _scratchVel: GridSampleOut = {
  u: 1,
  v: 0,
  w: 0,
  speed: 1,
  pressureCoeffClamped: 0,
  vorticity: 0,
  isSeparated: false,
  sdfDist: 10,
};
const _catmullControlPool: THREE.Vector3[] = Array.from(
  { length: MAX_NODES_PER_FILAMENT },
  () => new THREE.Vector3()
);
const _catmullCurve = new THREE.CatmullRomCurve3([], false, 'centripetal');
const _catmullEvalPt = new THREE.Vector3();
const _smoothedNodesBuf: FilamentNode[] = Array.from(
  { length: MAX_NODES_PER_FILAMENT },
  () => ({
    x: 0,
    y: 0,
    z: 0,
    speed: 1,
    cp: 0,
    vorticity: 0,
    isSeparated: false,
  })
);

function computeFlowColorRGB(
  cpClamped: number,
  vorticity: number,
  isSeparated: boolean,
  role: SmokeRakeSeed['role'] | 'piv',
  outRgb: [number, number, number]
): void {
  if (isSeparated) {
    // Separated turbulent wake: warm coral-crimson
    outRgb[0] = 0.96;
    outRgb[1] = 0.34;
    outRgb[2] = 0.30;
    return;
  }
  if (role === 'tip' || vorticity > 1.35) {
    // Wingtip / strong vortex core: luminous sky cyan
    outRgb[0] = 0.28;
    outRgb[1] = 0.84;
    outRgb[2] = 0.99;
    return;
  }
  if (cpClamped < -0.25) {
    // Suction acceleration crest: vivid electric cyan-azure
    const t = Math.min(1, (-cpClamped - 0.25) / 1.4);
    outRgb[0] = 0.72 - 0.50 * t;
    outRgb[1] = 0.92 - 0.08 * t;
    outRgb[2] = 1.0;
    return;
  }
  if (cpClamped > 0.22) {
    // Forward stagnation compression: warm amber-gold
    const t = Math.min(1, (cpClamped - 0.22) / 0.78);
    outRgb[0] = 0.94 + 0.05 * t;
    outRgb[1] = 0.85 - 0.24 * t;
    outRgb[2] = 0.70 - 0.52 * t;
    return;
  }
  if (role === 'piv') {
    outRgb[0] = 0.52;
    outRgb[1] = 0.88;
    outRgb[2] = 0.98;
    return;
  }
  // Attached freestream smoke core: clean icy white-blue
  outRgb[0] = 0.82;
  outRgb[1] = 0.93;
  outRgb[2] = 1.0;
}

const _tmpRgb: [number, number, number] = [0.85, 0.94, 1.0];

function createSmokeRibbonShaderMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uFlowSpeed: { value: 2.2 },
      uSmokeDensity: { value: 0.8 },
      uUnsteady: { value: 0.0 },
    },
    vertexShader: `
      uniform float uTime;
      uniform float uFlowSpeed;
      uniform float uUnsteady;

      attribute vec3 aTangent;
      attribute float aSide;
      attribute vec3 aColor;
      attribute vec4 aParams;
      attribute float aWakeAmp;

      varying float vCross;
      varying float vArcDist;
      varying float vUFrac;
      varying float vAlpha;
      varying vec3 vColor;

      void main() {
        vCross = aSide;
        vArcDist = aParams.x;
        vUFrac = aParams.y;
        vAlpha = aParams.w;
        vColor = aColor;

        vec3 basePos = position;
        if (uUnsteady > 0.01 && aWakeAmp > 0.001) {
          float wakePhase = position.x * 1.15 - uTime * uFlowSpeed * 1.9;
          float swayY = cos(wakePhase * 0.85 + position.z * 0.45) * 0.24 * aWakeAmp * uUnsteady;
          float swayZ = sin(wakePhase + position.y * 0.55) * 0.32 * aWakeAmp * uUnsteady;
          basePos.y += swayY;
          basePos.z += swayZ;
        }

        vec3 viewDir = normalize(cameraPosition - basePos);
        vec3 tanDir = normalize(aTangent);
        vec3 sideDir = cross(tanDir, viewDir);
        float sLen = length(sideDir);
        if (sLen < 0.001) {
          sideDir = normalize(cross(tanDir, vec3(0.0, 1.0, 0.001)));
        } else {
          sideDir /= sLen;
        }

        vec3 worldPos = basePos + sideDir * (aSide * aParams.z);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(worldPos, 1.0);
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform float uFlowSpeed;
      uniform float uSmokeDensity;
      uniform float uUnsteady;

      varying float vCross;
      varying float vArcDist;
      varying float vUFrac;
      varying float vAlpha;
      varying vec3 vColor;

      void main() {
        float radial = exp(-vCross * vCross * 4.2);
        float endFade = smoothstep(0.0, 0.055, vUFrac) * (1.0 - smoothstep(0.84, 1.0, vUFrac));
        float wavePhase = vArcDist * 1.45 - uTime * uFlowSpeed * (1.0 + 0.35 * uUnsteady);
        float wisps = 0.72 + 0.28 * (0.65 * sin(wavePhase) + 0.35 * sin(wavePhase * 2.3 + 1.1));
        vec3 finalCol = mix(vColor, vec3(0.96, 0.99, 1.0), radial * 0.32);
        float alpha = radial * endFade * wisps * vAlpha * uSmokeDensity;
        if (alpha < 0.01) discard;
        gl_FragColor = vec4(finalCol, clamp(alpha, 0.0, 0.85));
      }
    `,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
}

function createPivParticleShaderMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uOpacity: { value: 0.9 },
    },
    vertexShader: `
      attribute float aAlpha;
      attribute vec3 aColor;
      varying float vAlpha;
      varying vec3 vColor;
      void main() {
        vAlpha = aAlpha;
        vColor = aColor;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform float uOpacity;
      varying float vAlpha;
      varying vec3 vColor;
      void main() {
        float a = vAlpha * uOpacity;
        if (a < 0.01) discard;
        gl_FragColor = vec4(vColor, clamp(a, 0.0, 0.95));
      }
    `,
    transparent: true,
    depthWrite: false,
  });
}

function createMachShockShaderMaterial(intensity = 1.0): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uMach: { value: 1.2 },
      uFlowSpeed: { value: 3.0 },
      uIntensity: { value: intensity },
    },
    vertexShader: `
      varying vec3 vNormalView;
      varying vec3 vViewPos;
      varying float vAxial;
      varying float vAngle;

      void main() {
        vAxial = 1.0 - uv.y;
        vAngle = uv.x * 6.2831853;
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vViewPos = -mvPos.xyz;
        vNormalView = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform float uMach;
      uniform float uFlowSpeed;
      uniform float uIntensity;

      varying vec3 vNormalView;
      varying vec3 vViewPos;
      varying float vAxial;
      varying float vAngle;

      void main() {
        vec3 N = normalize(vNormalView);
        vec3 V = normalize(vViewPos);
        float ndotv = abs(dot(N, V));

        // Optical Schlieren grazing-angle brightness (sharp refractive sheet at silhouette edge)
        float fresnelRim = pow(1.0 - clamp(ndotv, 0.0, 1.0), 3.4);
        float innerSheen = pow(1.0 - clamp(ndotv, 0.0, 1.0), 1.35) * 0.11;

        // Smooth tip entry & soft downstream fade
        float apexFade = smoothstep(0.0, 0.055, vAxial);
        float tailFade = pow(1.0 - smoothstep(0.16, 1.0, vAxial), 1.45);

        // Acoustic N-wave pressure ripples advecting downstream (seamless around circumference)
        float wave1 = 0.88 + 0.12 * sin(vAxial * 34.0 - uTime * uFlowSpeed * 6.2 + sin(vAngle * 3.0) * 0.55);
        float wave2 = 0.93 + 0.07 * sin(vAxial * 70.0 - uTime * uFlowSpeed * 9.8 - cos(vAngle * 5.0) * 0.45);
        float frontGain = 0.65 + 0.35 * exp(-vAxial * 3.2);

        // Compression heating tint: cool atmospheric cyan-white at Mach 1.0..1.35 -> warm amber/plasma edge at Mach 1.6+
        float heatT = smoothstep(1.28, 2.35, uMach);
        vec3 coolShock = vec3(0.74, 0.91, 1.0);
        vec3 hotShock = vec3(1.0, 0.71, 0.38);
        vec3 baseHue = mix(coolShock, hotShock, heatT);
        vec3 finalCol = mix(baseHue, vec3(0.98, 0.99, 1.0), fresnelRim * 0.65);

        float alpha = (fresnelRim * 0.78 + innerSheen) * apexFade * tailFade * wave1 * wave2 * frontGain * uIntensity;
        if (alpha < 0.004) discard;
        gl_FragColor = vec4(finalCol, clamp(alpha, 0.0, 0.72));
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
}

function createVaporConeShaderMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uFlowSpeed: { value: 2.8 },
      uVaporAlpha: { value: 0.0 },
    },
    vertexShader: `
      varying vec3 vNormalView;
      varying vec3 vViewPos;
      varying float vAxial;
      varying float vAngle;

      void main() {
        vAxial = 1.0 - uv.y;
        vAngle = uv.x * 6.2831853;
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vViewPos = -mvPos.xyz;
        vNormalView = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform float uFlowSpeed;
      uniform float uVaporAlpha;

      varying vec3 vNormalView;
      varying vec3 vViewPos;
      varying float vAxial;
      varying float vAngle;

      void main() {
        if (uVaporAlpha <= 0.005) discard;
        vec3 N = normalize(vNormalView);
        vec3 V = normalize(vViewPos);
        float ndotv = abs(dot(N, V));

        // Soft volumetric mist weighting (brightest at gentle grazing edge without hard silhouette line)
        float edgeGlow = pow(1.0 - clamp(ndotv, 0.0, 1.0), 1.45) * 0.65 + 0.35;
        float axialGauss = exp(-pow((vAxial - 0.34) / 0.25, 2.0));
        float frontEdge = smoothstep(0.02, 0.22, vAxial);

        // Seamless wispy Prandtl-Glauert condensation turbulence
        float n1 = sin(vAxial * 18.0 - uTime * uFlowSpeed * 4.5 + sin(vAngle * 4.0) * 1.1);
        float n2 = cos(vAxial * 33.0 - uTime * uFlowSpeed * 7.2 + cos(vAngle * 7.0) * 0.9);
        float mist = 0.58 + 0.42 * (0.6 * n1 + 0.4 * n2);

        float alpha = edgeGlow * axialGauss * frontEdge * mist * uVaporAlpha;
        if (alpha < 0.005) discard;
        vec3 mistCol = mix(vec3(0.84, 0.93, 1.0), vec3(0.98, 0.99, 1.0), mist);
        gl_FragColor = vec4(mistCol, clamp(alpha, 0.0, 0.48));
      }
    `,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
}

const MAX_AFTERBURNER_NOZZLES = 4;

interface AfterburnerNozzleRig {
  root: THREE.Group;
  coreMesh: THREE.Mesh;
  mantleMesh: THREE.Mesh;
  throatMesh: THREE.Mesh;
}

function createAfterburnerCoreShaderMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uThrottle: { value: 0.6 },
      uFlowSpeed: { value: 3.0 },
      uDiamondCount: { value: 5.5 },
    },
    vertexShader: `
      uniform float uTime;
      uniform float uThrottle;
      uniform float uFlowSpeed;
      uniform float uDiamondCount;

      varying vec3 vNormalView;
      varying vec3 vViewPos;
      varying float vAxial;
      varying float vAngle;

      void main() {
        vAxial = clamp(1.0 - uv.y, 0.0, 1.0);
        vAngle = uv.x * 6.2831853;

        vec3 pos = position;
        // Prandtl-Meyer supersonic expansion-compression wave pinch along exhaust column
        float cellPhase = vAxial * uDiamondCount * 6.2831853;
        float shockPinch = 1.0 + 0.14 * sin(cellPhase) * exp(-vAxial * 1.45) * smoothstep(0.0, 0.08, vAxial);
        pos.yz *= shockPinch;

        // Subtle high-frequency downstream shear flutter
        float flutterAmp = pow(vAxial, 1.4) * (0.015 + 0.03 * uThrottle);
        pos.y += sin(vAxial * 14.0 - uTime * uFlowSpeed * 11.0 + sin(vAngle * 2.0)) * flutterAmp;
        pos.z += cos(vAxial * 13.0 - uTime * uFlowSpeed * 10.5 + cos(vAngle * 2.0)) * flutterAmp;

        vec4 mvPos = modelViewMatrix * vec4(pos, 1.0);
        vViewPos = -mvPos.xyz;
        vNormalView = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform float uThrottle;
      uniform float uFlowSpeed;
      uniform float uDiamondCount;

      varying vec3 vNormalView;
      varying vec3 vViewPos;
      varying float vAxial;
      varying float vAngle;

      void main() {
        vec3 N = normalize(vNormalView);
        vec3 V = normalize(vViewPos);
        float ndotv = clamp(abs(dot(N, V)), 0.0, 1.0);

        // Volumetric soft column falloff (no hard mesh silhouette)
        float volCore = pow(ndotv, 1.35);
        float tightCenter = pow(ndotv, 2.6);

        // Axial nozzle exit entry & clean downstream dissipation
        float rootEntry = smoothstep(0.0, 0.045, vAxial);
        float tailFade = pow(1.0 - smoothstep(0.14, 1.0, vAxial), 1.55);

        // Standing Mach shock diamonds (Prandtl-Meyer compression nodes)
        float cellWave = 0.5 + 0.5 * sin(vAxial * uDiamondCount * 6.2831853 - 0.85);
        float diamondBody = pow(cellWave, 4.2) * exp(-vAxial * 1.35);
        float shockDisk = pow(cellWave, 12.0) * exp(-vAxial * 1.65) * tightCenter;

        // High-speed supersonic acoustic shear ripples (seamless around circumference)
        float turb1 = 0.90 + 0.10 * sin(vAxial * 28.0 - uTime * uFlowSpeed * 16.0 + sin(vAngle * 3.0) * 0.7);
        float turb2 = 0.92 + 0.08 * cos(vAxial * 52.0 - uTime * uFlowSpeed * 24.0 - cos(vAngle * 5.0) * 0.5);
        float flicker = turb1 * turb2;

        // Physical jet-plume color ramp: blue-white shock nodes -> incandescent gold -> fiery amber -> crimson tail
        vec3 deepTail = vec3(0.86, 0.22, 0.04);
        vec3 midAmber = vec3(1.0, 0.52, 0.12);
        vec3 hotGold = vec3(1.0, 0.82, 0.44);
        vec3 shockBlueWhite = vec3(0.76, 0.90, 1.0);
        vec3 nozzleWhite = vec3(1.0, 0.96, 0.88);

        vec3 baseCol = mix(midAmber, deepTail, smoothstep(0.22, 0.88, vAxial));
        baseCol = mix(baseCol, hotGold, exp(-vAxial * 3.2) * 0.85 + diamondBody * 0.55);
        baseCol = mix(baseCol, nozzleWhite, exp(-vAxial * 9.5) * tightCenter);
        baseCol = mix(baseCol, shockBlueWhite, clamp(shockDisk * 1.35 + diamondBody * 0.35 * uThrottle, 0.0, 0.92));

        float intensity = (0.34 + 0.82 * diamondBody + 0.65 * shockDisk) * (0.48 + 0.52 * uThrottle);
        float alpha = volCore * rootEntry * tailFade * flicker * intensity;
        if (alpha < 0.005) discard;
        gl_FragColor = vec4(baseCol * (1.05 + 0.45 * shockDisk), clamp(alpha, 0.0, 0.95));
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
}

function createAfterburnerMantleShaderMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uThrottle: { value: 0.6 },
      uFlowSpeed: { value: 3.0 },
    },
    vertexShader: `
      uniform float uTime;
      uniform float uThrottle;
      uniform float uFlowSpeed;

      varying vec3 vNormalView;
      varying vec3 vViewPos;
      varying float vAxial;
      varying float vAngle;

      void main() {
        vAxial = clamp(1.0 - uv.y, 0.0, 1.0);
        vAngle = uv.x * 6.2831853;

        vec3 pos = position;
        float swayAmp = pow(vAxial, 1.25) * (0.025 + 0.045 * uThrottle);
        pos.y += cos(vAxial * 10.0 - uTime * uFlowSpeed * 9.5 + sin(vAngle * 2.0)) * swayAmp;
        pos.z += sin(vAxial * 11.0 - uTime * uFlowSpeed * 9.0 + cos(vAngle * 2.0)) * swayAmp;

        vec4 mvPos = modelViewMatrix * vec4(pos, 1.0);
        vViewPos = -mvPos.xyz;
        vNormalView = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform float uThrottle;
      uniform float uFlowSpeed;

      varying vec3 vNormalView;
      varying vec3 vViewPos;
      varying float vAxial;
      varying float vAngle;

      void main() {
        vec3 N = normalize(vNormalView);
        vec3 V = normalize(vViewPos);
        float ndotv = clamp(abs(dot(N, V)), 0.0, 1.0);

        float softVol = pow(ndotv, 1.95);
        float entry = smoothstep(0.0, 0.08, vAxial);
        float tailFade = pow(1.0 - smoothstep(0.10, 1.0, vAxial), 1.8);

        // Advecting turbulent shear eddies
        float w1 = sin(vAxial * 19.0 - uTime * uFlowSpeed * 13.5 + sin(vAngle * 3.0) * 1.15);
        float w2 = cos(vAxial * 37.0 - uTime * uFlowSpeed * 19.5 - cos(vAngle * 5.0) * 0.85);
        float wisps = 0.62 + 0.38 * (0.62 * w1 + 0.38 * w2);

        vec3 innerFlame = vec3(1.0, 0.62, 0.18);
        vec3 outerEmber = vec3(0.88, 0.20, 0.04);
        vec3 col = mix(innerFlame, outerEmber, smoothstep(0.10, 0.78, vAxial));

        float alpha = softVol * entry * tailFade * wisps * (0.24 + 0.28 * uThrottle);
        if (alpha < 0.004) discard;
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.55));
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
}

function createAfterburnerThroatGlowMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uThrottle: { value: 0.6 },
    },
    vertexShader: `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform float uThrottle;
      varying vec2 vUv;

      void main() {
        vec2 p = vUv * 2.0 - 1.0;
        float r = length(p);
        if (r > 1.0) discard;

        float angle = atan(p.y, p.x);
        float vane = 0.90 + 0.10 * sin(angle * 12.0 + uTime * 22.0);
        float core = exp(-r * r * 3.4);
        float ring = exp(-pow((r - 0.55) / 0.18, 2.0)) * 0.55;
        float glow = (core + ring) * (1.0 - smoothstep(0.72, 1.0, r)) * vane * (0.5 + 0.5 * uThrottle);

        vec3 throatCol = mix(vec3(1.0, 0.52, 0.14), vec3(1.0, 0.95, 0.85), core);
        if (glow < 0.01) discard;
        gl_FragColor = vec4(throatCol, clamp(glow, 0.0, 0.95));
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
}

function packSmokeFilamentsToMesh(
  mesh: THREE.Mesh | null,
  filaments: UnsteadyFilamentState[],
  viscosity: number,
  smokeDensity: number
): void {
  if (!mesh) return;
  const geo = mesh.geometry;
  const posArr = (geo.attributes.position as THREE.BufferAttribute).array as Float32Array;
  const tanArr = (geo.attributes.aTangent as THREE.BufferAttribute).array as Float32Array;
  const sideArr = (geo.attributes.aSide as THREE.BufferAttribute).array as Float32Array;
  const colArr = (geo.attributes.aColor as THREE.BufferAttribute).array as Float32Array;
  const paramArr = (geo.attributes.aParams as THREE.BufferAttribute).array as Float32Array;
  const wakeArr = (geo.attributes.aWakeAmp as THREE.BufferAttribute).array as Float32Array;
  const idxArr = geo.index!.array as Uint32Array;

  let vOffset = 0;
  let iOffset = 0;
  const densityScale = 0.65 + 0.45 * Math.max(0.25, Math.min(1.5, smokeDensity));

  const fCount = Math.min(MAX_FILAMENTS, filaments.length);
  for (let f = 0; f < fCount; f++) {
    const fil = filaments[f];
    const rawNodes = fil.nodes;
    const rawLen = Math.min(MAX_NODES_PER_FILAMENT, rawNodes.length);
    if (rawLen < 2) continue;

    // Smooth filament centerline via centripetal THREE.CatmullRomCurve3 (zero-GC pre-allocated buffers)
    const ctrlPts = _catmullCurve.points;
    ctrlPts.length = 0;
    let prevX = Infinity;
    let prevY = Infinity;
    let prevZ = Infinity;
    for (let j = 0; j < rawLen; j++) {
      const rn = rawNodes[j];
      if (j === 0 || Math.hypot(rn.x - prevX, rn.y - prevY, rn.z - prevZ) > 1e-3) {
        const pv = _catmullControlPool[ctrlPts.length];
        pv.set(rn.x, rn.y, rn.z);
        ctrlPts.push(pv);
        prevX = rn.x;
        prevY = rn.y;
        prevZ = rn.z;
      }
    }

    let nodes: FilamentNode[];
    let nCount: number;
    if (ctrlPts.length >= 4) {
      nCount = Math.min(MAX_NODES_PER_FILAMENT, Math.max(ctrlPts.length, Math.round(ctrlPts.length * 1.15)));
      const lastRawIdx = rawLen - 1;
      for (let j = 0; j < nCount; j++) {
        const uFrac = j / (nCount - 1);
        _catmullCurve.getPoint(uFrac, _catmullEvalPt);

        const fIdx = uFrac * lastRawIdx;
        const i0 = Math.min(lastRawIdx, Math.floor(fIdx));
        const i1 = Math.min(lastRawIdx, i0 + 1);
        const alpha = fIdx - i0;
        const aNode = rawNodes[i0];
        const bNode = rawNodes[i1];

        const dst = _smoothedNodesBuf[j];
        dst.x = _catmullEvalPt.x;
        dst.y = _catmullEvalPt.y;
        dst.z = _catmullEvalPt.z;
        dst.speed = aNode.speed + (bNode.speed - aNode.speed) * alpha;
        dst.cp = aNode.cp + (bNode.cp - aNode.cp) * alpha;
        dst.vorticity = aNode.vorticity + (bNode.vorticity - aNode.vorticity) * alpha;
        dst.isSeparated = alpha < 0.5 ? aNode.isSeparated : bNode.isSeparated;
      }
      nodes = _smoothedNodesBuf;
    } else {
      nodes = rawNodes;
      nCount = rawLen;
    }

    const baseVert = vOffset;
    let arcDist = 0;
    for (let j = 0; j < nCount; j++) {
      const cur = nodes[j];
      const prev = j > 0 ? nodes[j - 1] : cur;
      const next = j < nCount - 1 ? nodes[j + 1] : cur;
      if (j > 0) {
        arcDist += Math.hypot(cur.x - prev.x, cur.y - prev.y, cur.z - prev.z);
      }

      let tx = next.x - prev.x;
      let ty = next.y - prev.y;
      let tz = next.z - prev.z;
      const tLen = Math.hypot(tx, ty, tz) || 1;
      tx /= tLen;
      ty /= tLen;
      tz /= tLen;

      computeFlowColorRGB(cur.cp, cur.vorticity, cur.isSeparated, fil.seed.role, _tmpRgb);

      // Mass-conservation narrowing where speed accelerates + downstream wake diffusion
      const speedRatio = Math.max(0.45, Math.min(2.2, cur.speed / 1.2));
      const wakeSpread = Math.sqrt(1 + 0.075 * arcDist * (0.4 + viscosity * 2.2));
      const roleWidth = fil.seed.role === 'tip' ? 0.042 : 0.052;
      const halfWidth =
        (roleWidth * wakeSpread * densityScale) / Math.pow(speedRatio, 0.35) +
        Math.min(0.025, cur.vorticity * 0.008);

      const uFrac = j / (nCount - 1);
      const roleAlpha = fil.seed.role === 'tip' ? 0.88 : 0.72;
      const wakeAtten = 1.0 / (1.0 + 0.028 * arcDist * (0.3 + viscosity));
      const localAlpha = roleAlpha * wakeAtten;

      const nozzleRamp = Math.max(0, Math.min(1, (uFrac - 0.14) / 0.26));
      const wakeRamp = cur.x > -0.35 ? Math.max(0, Math.min(1, (cur.x + 0.35) / 2.2)) : 0;
      const sepGain = cur.isSeparated ? 1.0 : Math.min(0.65, cur.vorticity * 0.35);
      const wakeAmp = nozzleRamp * Math.max(wakeRamp * 0.72, sepGain * wakeRamp);

      for (const side of [-1, 1]) {
        const p3 = vOffset * 3;
        const p4 = vOffset * 4;
        posArr[p3] = cur.x;
        posArr[p3 + 1] = cur.y;
        posArr[p3 + 2] = cur.z;

        tanArr[p3] = tx;
        tanArr[p3 + 1] = ty;
        tanArr[p3 + 2] = tz;

        sideArr[vOffset] = side;
        wakeArr[vOffset] = wakeAmp;

        colArr[p3] = _tmpRgb[0];
        colArr[p3 + 1] = _tmpRgb[1];
        colArr[p3 + 2] = _tmpRgb[2];

        paramArr[p4] = arcDist;
        paramArr[p4 + 1] = uFrac;
        paramArr[p4 + 2] = halfWidth;
        paramArr[p4 + 3] = localAlpha;

        vOffset++;
      }

      if (j < nCount - 1) {
        const a = baseVert + j * 2;
        const b = a + 1;
        const c = a + 2;
        const d = a + 3;
        idxArr[iOffset++] = a;
        idxArr[iOffset++] = b;
        idxArr[iOffset++] = c;
        idxArr[iOffset++] = b;
        idxArr[iOffset++] = d;
        idxArr[iOffset++] = c;
      }
    }
  }

  (geo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
  (geo.attributes.aTangent as THREE.BufferAttribute).needsUpdate = true;
  (geo.attributes.aSide as THREE.BufferAttribute).needsUpdate = true;
  (geo.attributes.aColor as THREE.BufferAttribute).needsUpdate = true;
  (geo.attributes.aParams as THREE.BufferAttribute).needsUpdate = true;
  (geo.attributes.aWakeAmp as THREE.BufferAttribute).needsUpdate = true;
  geo.index!.needsUpdate = true;
  geo.setDrawRange(0, iOffset);
}

export const WindTunnelCanvasWebGL: React.FC<WindTunnelCanvasWebGLProps> = ({
  params,
  onParamChange,
  telemetry,
  telemetrySynced = true,
  isPaused,
  onFallbackToCanvas,
  onOpenModelInspector,
  customGlbAsset = null,
  customAirfoilCoords = null,
  onFlowProfileChange,
  onProcessingChange,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const animFrameIdRef = useRef<number | null>(null);

  // Live state refs
  const customGlbAssetRef = useRef<CustomGlbAsset | null>(customGlbAsset);
  customGlbAssetRef.current = customGlbAsset;
  const customAirfoilCoordsRef = useRef<[number, number][] | null>(customAirfoilCoords);
  customAirfoilCoordsRef.current = customAirfoilCoords;
  const activeCalibrationRef = useRef<AeroCalibration | null>(
    params.modelType === 'custom_glb' && customGlbAsset ? customGlbAsset.calibration : null
  );
  activeCalibrationRef.current =
    params.modelType === 'custom_glb' && customGlbAsset ? customGlbAsset.calibration : null;
  const flowFieldRef = useRef<FlowField3DResult | null>(null);
  const pivSeedSignatureRef = useRef<string>('');
  const onFlowProfileChangeRef = useRef(onFlowProfileChange);
  onFlowProfileChangeRef.current = onFlowProfileChange;
  const onProcessingChangeRef = useRef(onProcessingChange);
  onProcessingChangeRef.current = onProcessingChange;

  // Model & Simulation Roots
  const aircraftGroupRef = useRef<THREE.Group | null>(null);
  const glbRootRef = useRef<THREE.Group | null>(null);
  const isGlbCustomRef = useRef<boolean>(false);
  const proceduralMeshRef = useRef<THREE.Group | null>(null);
  const quiverGroupRef = useRef<THREE.Group | null>(null);
  const smokeRibbonMeshRef = useRef<THREE.Mesh | null>(null);
  const smokeShaderMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const smokeFilamentsRef = useRef<UnsteadyFilamentState[]>([]);
  const smokeUnsteadyRef = useRef<boolean>(false);
  const pivLinesRef = useRef<THREE.LineSegments | null>(null);
  const pivShaderMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const pivDirtyRef = useRef<boolean>(true);
  const lastFlowPhysicsKeyRef = useRef<string>('');
  const pivStateRef = useRef<{
    count: number;
    x: Float32Array;
    y: Float32Array;
    z: Float32Array;
    age: Float32Array;
    innerFlag: Uint8Array;
  }>({
    count: 0,
    x: new Float32Array(MAX_PIV_PARTICLES),
    y: new Float32Array(MAX_PIV_PARTICLES),
    z: new Float32Array(MAX_PIV_PARTICLES),
    age: new Float32Array(MAX_PIV_PARTICLES),
    innerFlag: new Uint8Array(MAX_PIV_PARTICLES),
  });

  const machConeMeshRef = useRef<THREE.Mesh | null>(null);
  const machWingConeMeshRef = useRef<THREE.Mesh | null>(null);
  const machVaporMeshRef = useRef<THREE.Mesh | null>(null);
  const machShockMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const machWingMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const machVaporMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const forceVectorsGroupRef = useRef<THREE.Group | null>(null);
  const afterburnerGroupRef = useRef<THREE.Group | null>(null);
  const afterburnerNozzlesRef = useRef<AfterburnerNozzleRig[]>([]);
  const afterburnerCoreMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const afterburnerMantleMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const afterburnerThroatMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const afterburnerLightRef = useRef<THREE.PointLight | null>(null);
  const proceduralExhaustRef = useRef<Array<{ x: number; y: number; z: number }> | null>(null);
  const bodyAnnotationsGroupRef = useRef<THREE.Group | null>(null);
  const worldAnnotationsGroupRef = useRef<THREE.Group | null>(null);

  // Live prop refs for zero-rebind 60fps loop
  const paramsRef = useRef(params);
  paramsRef.current = params;
  const telemetryRef = useRef(telemetry);
  telemetryRef.current = telemetry;
  const isPausedRef = useRef(isPaused);
  isPausedRef.current = isPaused;
  const simTimeRef = useRef<number>(0);

  // UI state
  const [activePreset, setActivePreset] = useState<'iso' | 'side' | 'top' | 'front' | 'chase'>('iso');
  const [isAutoOrbit, setIsAutoOrbit] = useState<boolean>(false);
  const isAutoOrbitRef = useRef<boolean>(false);
  isAutoOrbitRef.current = isAutoOrbit;
  const onFallbackRef = useRef(onFallbackToCanvas);
  onFallbackRef.current = onFallbackToCanvas;
  const [webglUnavailable, setWebglUnavailable] = useState<boolean>(false);
  const [modelLoading, setModelLoading] = useState<boolean>(true);
  const [loadProgress, setLoadProgress] = useState<number>(0);
  const [loadError, setLoadError] = useState<string | null>(null);
  const sharedHeatmapMatRef = useRef<THREE.MeshStandardMaterial | null>(null);
  const sharedWireMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const sharedXrayMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const prevShadingRef = useRef<'pbr' | 'wireframe' | 'cfdHeatmap' | 'xray'>('pbr');
  const [surfaceVersion, setSurfaceVersion] = useState<number>(0);
  const [flowMetaVersion, setFlowMetaVersion] = useState<number>(0);
  const [isFlowUpdating, setIsFlowUpdating] = useState<boolean>(false);
  const [isHeatmapUpdating, setIsHeatmapUpdating] = useState<boolean>(false);
  const flowReqIdRef = useRef<number>(0);
  const heatmapReqIdRef = useRef<number>(0);

  const activeShading: 'pbr' | 'wireframe' | 'cfdHeatmap' | 'xray' =
    params.renderShading ?? (params.show_heatmap ? 'cfdHeatmap' : 'pbr');

  const processingLabel = isHeatmapUpdating
    ? 'Computing Cp Heatmap…'
    : isFlowUpdating
      ? 'Updating 3D Flow Field…'
      : !telemetrySynced
        ? 'Solving Aerodynamics…'
        : '';
  const isEffectBusy = !modelLoading && !webglUnavailable && processingLabel.length > 0;

  useEffect(() => {
    onProcessingChangeRef.current?.(isEffectBusy, processingLabel);
  }, [isEffectBusy, processingLabel]);

  useEffect(() => {
    return () => {
      onProcessingChangeRef.current?.(false, '');
    };
  }, []);

  // Sync Audio with simulation speed & stall
  useEffect(() => {
    if (params.audio_enabled) {
      windTunnelAudio.start();
      windTunnelAudio.update(params.airspeed_kts, telemetry.mach, telemetry.isStalled);
    } else {
      windTunnelAudio.stop();
    }
  }, [params.audio_enabled, params.airspeed_kts, telemetry.mach, telemetry.isStalled]);

  // Main Three.js Scene Initialization
  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    const width = mount.clientWidth || 900;
    const height = mount.clientHeight || 560;

    // 1. Scene (--dark: #0D1114)
    const scene = new THREE.Scene();
    sceneRef.current = scene;
    scene.background = new THREE.Color(0x0d1114);
    scene.fog = new THREE.FogExp2(0x0d1114, 0.011);

    // 2. Camera
    const camera = new THREE.PerspectiveCamera(40, width / height, 0.1, 400);
    camera.position.set(-15, 7.5, 15);
    cameraRef.current = camera;

    // 3. Renderer (safely probed; preserveDrawingBuffer disabled for full swap throughput—snapshots re-render synchronously)
    const renderer = createSafeWebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
    });
    if (!renderer) {
      setWebglUnavailable(true);
      setModelLoading(false);
      onFallbackRef.current?.();
      return;
    }

    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.25;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    mount.innerHTML = '';
    mount.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    // Studio IBL environment for crisp metallic PBR reflections
    let envTex: THREE.Texture | null = null;
    try {
      const pmremGenerator = new THREE.PMREMGenerator(renderer);
      envTex = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
      scene.environment = envTex;
      pmremGenerator.dispose();
    } catch {
      // Fallback gracefully if PMREM fails on constrained drivers
    }

    const handleContextLost = (e: Event) => {
      e.preventDefault();
      setWebglUnavailable(true);
      onFallbackRef.current?.();
    };
    renderer.domElement.addEventListener('webglcontextlost', handleContextLost, false);

    // 4. OrbitControls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.maxDistance = 50;
    controls.minDistance = 3.5;
    controls.target.set(0, 0, 0);
    controlsRef.current = controls;

    // 5. Studio 3-Point + Hemisphere Lighting Rig
    const hemi = new THREE.HemisphereLight(0xe8f3fa, 0x151a1e, 0.85);
    scene.add(hemi);

    const key = new THREE.DirectionalLight(0xffffff, 2.4);
    key.position.set(-16, 22, 16);
    scene.add(key);

    const rim = new THREE.DirectionalLight(0x38bdf8, 1.4);
    rim.position.set(18, -8, -14);
    scene.add(rim);

    // 6. Chamber Floor Grid (--dark-surface & --accent)
    const gridFloor = new THREE.GridHelper(36, 36, 0x1769aa, 0x1e2730);
    gridFloor.position.y = -4.5;
    scene.add(gridFloor);

    // Lateral rails
    const railMat = new THREE.LineBasicMaterial({ color: 0x1769aa, transparent: true, opacity: 0.4 });
    for (const rz of [-8, 8]) {
      const railGeo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(-18, -4.5, rz),
        new THREE.Vector3(18, -4.5, rz),
      ]);
      scene.add(new THREE.Line(railGeo, railMat));
    }

    // 7. Aircraft Root Group & Shared Shading Pool
    const aircraftGroup = new THREE.Group();
    aircraftGroup.name = 'AircraftGroup';
    scene.add(aircraftGroup);
    aircraftGroupRef.current = aircraftGroup;

    const sharedHeatmapMat = createSharedHeatmapMaterial();
    const sharedWireMat = createSharedWireframeMaterial();
    const sharedXrayMat = createSharedXrayMaterial();
    sharedHeatmapMatRef.current = sharedHeatmapMat;
    sharedWireMatRef.current = sharedWireMat;
    sharedXrayMatRef.current = sharedXrayMat;

    // Volumetric Supersonic Afterburner Exhaust Pool (up to 4 nozzles: F-22 twin + Concorde quad)
    const abGroup = new THREE.Group();
    abGroup.name = 'AfterburnerExhaustGroup';
    aircraftGroup.add(abGroup);
    afterburnerGroupRef.current = abGroup;

    const abCoreGeo = new THREE.CylinderGeometry(1.0, 0.42, 1.0, 40, 48, true);
    abCoreGeo.translate(0, -0.5, 0);
    abCoreGeo.rotateZ(Math.PI / 2);

    const abMantleGeo = new THREE.CylinderGeometry(1.18, 0.28, 1.0, 36, 40, true);
    abMantleGeo.translate(0, -0.5, 0);
    abMantleGeo.rotateZ(Math.PI / 2);

    const abThroatGeo = new THREE.CircleGeometry(1.0, 32);
    abThroatGeo.rotateY(Math.PI / 2);

    const abCoreMat = createAfterburnerCoreShaderMaterial();
    const abMantleMat = createAfterburnerMantleShaderMaterial();
    const abThroatMat = createAfterburnerThroatGlowMaterial();
    afterburnerCoreMatRef.current = abCoreMat;
    afterburnerMantleMatRef.current = abMantleMat;
    afterburnerThroatMatRef.current = abThroatMat;

    const nozzlePool: AfterburnerNozzleRig[] = [];
    for (let i = 0; i < MAX_AFTERBURNER_NOZZLES; i++) {
      const nozzleRoot = new THREE.Group();
      nozzleRoot.visible = false;

      const mantleMesh = new THREE.Mesh(abMantleGeo, abMantleMat);
      mantleMesh.frustumCulled = false;
      mantleMesh.renderOrder = 14;
      nozzleRoot.add(mantleMesh);

      const coreMesh = new THREE.Mesh(abCoreGeo, abCoreMat);
      coreMesh.frustumCulled = false;
      coreMesh.renderOrder = 15;
      nozzleRoot.add(coreMesh);

      const throatMesh = new THREE.Mesh(abThroatGeo, abThroatMat);
      throatMesh.frustumCulled = false;
      throatMesh.renderOrder = 16;
      nozzleRoot.add(throatMesh);

      abGroup.add(nozzleRoot);
      nozzlePool.push({ root: nozzleRoot, coreMesh, mantleMesh, throatMesh });
    }
    afterburnerNozzlesRef.current = nozzlePool;

    const abLight = new THREE.PointLight(0xff8c38, 0.0, 9.5, 1.8);
    abLight.position.set(5.8, -0.3, 0);
    abGroup.add(abLight);
    afterburnerLightRef.current = abLight;
    abGroup.visible = false;

    // 8. Vector Quiver Group
    const quiverGroup = new THREE.Group();
    scene.add(quiverGroup);
    quiverGroupRef.current = quiverGroup;

    // 9. Volumetric Billboarded Smoke Streamlines / Streaklines Ribbon Mesh
    const smokeGeo = new THREE.BufferGeometry();
    smokeGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(MAX_SMOKE_VERTS * 3), 3));
    smokeGeo.setAttribute('aTangent', new THREE.BufferAttribute(new Float32Array(MAX_SMOKE_VERTS * 3), 3));
    smokeGeo.setAttribute('aSide', new THREE.BufferAttribute(new Float32Array(MAX_SMOKE_VERTS), 1));
    smokeGeo.setAttribute('aColor', new THREE.BufferAttribute(new Float32Array(MAX_SMOKE_VERTS * 3), 3));
    smokeGeo.setAttribute('aParams', new THREE.BufferAttribute(new Float32Array(MAX_SMOKE_VERTS * 4), 4));
    smokeGeo.setAttribute('aWakeAmp', new THREE.BufferAttribute(new Float32Array(MAX_SMOKE_VERTS), 1));
    smokeGeo.setIndex(new THREE.BufferAttribute(new Uint32Array(MAX_SMOKE_INDICES), 1));
    smokeGeo.setDrawRange(0, 0);

    const smokeMat = createSmokeRibbonShaderMaterial();
    smokeShaderMatRef.current = smokeMat;
    const smokeMesh = new THREE.Mesh(smokeGeo, smokeMat);
    smokeMesh.frustumCulled = false;
    smokeMesh.renderOrder = 10;
    smokeMesh.visible = false;
    scene.add(smokeMesh);
    smokeRibbonMeshRef.current = smokeMesh;

    // 10. Lagrangian PIV Tracer Particle Streaks
    const pivGeo = new THREE.BufferGeometry();
    pivGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(MAX_PIV_PARTICLES * 2 * 3), 3));
    pivGeo.setAttribute('aAlpha', new THREE.BufferAttribute(new Float32Array(MAX_PIV_PARTICLES * 2), 1));
    pivGeo.setAttribute('aColor', new THREE.BufferAttribute(new Float32Array(MAX_PIV_PARTICLES * 2 * 3), 3));
    pivGeo.setDrawRange(0, 0);

    const pivMat = createPivParticleShaderMaterial();
    pivShaderMatRef.current = pivMat;
    const pivLines = new THREE.LineSegments(pivGeo, pivMat);
    pivLines.frustumCulled = false;
    pivLines.renderOrder = 11;
    pivLines.visible = false;
    scene.add(pivLines);
    pivLinesRef.current = pivLines;

    // 11. Supersonic Schlieren Mach Shockwave Cones & Transonic Prandtl-Glauert Vapor Collar
    const unitConeGeo = new THREE.CylinderGeometry(0.002, 1.0, 1.0, 96, 32, true);
    unitConeGeo.translate(0, -0.5, 0);
    unitConeGeo.rotateZ(Math.PI / 2);

    const primaryShockMat = createMachShockShaderMaterial(0.88);
    machShockMatRef.current = primaryShockMat;
    const machConeMesh = new THREE.Mesh(unitConeGeo, primaryShockMat);
    machConeMesh.frustumCulled = false;
    machConeMesh.renderOrder = 12;
    machConeMesh.visible = false;
    scene.add(machConeMesh);
    machConeMeshRef.current = machConeMesh;

    const wingShockMat = createMachShockShaderMaterial(0.45);
    machWingMatRef.current = wingShockMat;
    const machWingMesh = new THREE.Mesh(unitConeGeo, wingShockMat);
    machWingMesh.frustumCulled = false;
    machWingMesh.renderOrder = 12;
    machWingMesh.visible = false;
    scene.add(machWingMesh);
    machWingConeMeshRef.current = machWingMesh;

    const vaporGeo = new THREE.CylinderGeometry(0.14, 1.0, 1.0, 72, 24, true);
    vaporGeo.translate(0, -0.5, 0);
    vaporGeo.rotateZ(Math.PI / 2);
    const vaporMat = createVaporConeShaderMaterial();
    machVaporMatRef.current = vaporMat;
    const vaporMesh = new THREE.Mesh(vaporGeo, vaporMat);
    vaporMesh.frustumCulled = false;
    vaporMesh.renderOrder = 13;
    vaporMesh.visible = false;
    scene.add(vaporMesh);
    machVaporMeshRef.current = vaporMesh;

    // 12. Aerodynamic 3D Force Vectors
    const forceGroup = createAeroForceVectorsGroup();
    scene.add(forceGroup);
    forceVectorsGroupRef.current = forceGroup;

    // 12b. Phase 4 Engineering Annotations (Body-fixed chord markers + World-space downwash/trailing filaments)
    const bodyAnnGroup = new THREE.Group();
    bodyAnnGroup.name = 'BodyEngineeringAnnotations';
    aircraftGroup.add(bodyAnnGroup);
    bodyAnnotationsGroupRef.current = bodyAnnGroup;

    const worldAnnGroup = new THREE.Group();
    worldAnnGroup.name = 'WorldEngineeringAnnotations';
    scene.add(worldAnnGroup);
    worldAnnotationsGroupRef.current = worldAnnGroup;

    // 13. 60fps Render Loop
    let lastPerf = performance.now();
    const animate = () => {
      animFrameIdRef.current = requestAnimationFrame(animate);

      const now = performance.now();
      const dtReal = Math.min(0.05, Math.max(0.001, (now - lastPerf) * 0.001));
      lastPerf = now;

      if (document.hidden || mount.clientWidth === 0 || mount.clientHeight === 0) {
        return;
      }

      const curParams = paramsRef.current;
      const paused = isPausedRef.current;
      const ff = flowFieldRef.current;

      if (!paused) {
        simTimeRef.current += dtReal;
      }

      if (isAutoOrbitRef.current && controlsRef.current) {
        controlsRef.current.autoRotate = true;
        controlsRef.current.autoRotateSpeed = 1.2;
      } else if (controlsRef.current) {
        controlsRef.current.autoRotate = false;
      }

      const frame = ff?.meta.emitterFrame ?? null;
      const vInfTunnel = ff
        ? ff.meta.vInf
        : Math.max(0.4, ((curParams.airspeed_kts * 0.514444) / 180.0554) * 1.2);
      const shaderFlowSpd = Math.min(7.5, Math.max(1.2, vInfTunnel * 2.5));

      if (machShockMatRef.current && machConeMeshRef.current?.visible) {
        machShockMatRef.current.uniforms.uTime.value = simTimeRef.current;
        machShockMatRef.current.uniforms.uFlowSpeed.value = shaderFlowSpd;
      }
      if (machWingMatRef.current && machWingConeMeshRef.current?.visible) {
        machWingMatRef.current.uniforms.uTime.value = simTimeRef.current;
        machWingMatRef.current.uniforms.uFlowSpeed.value = shaderFlowSpd;
      }
      if (machVaporMatRef.current && machVaporMeshRef.current?.visible) {
        machVaporMatRef.current.uniforms.uTime.value = simTimeRef.current;
        machVaporMatRef.current.uniforms.uFlowSpeed.value = shaderFlowSpd;
      }

      if (sharedWireMatRef.current && sharedWireMatRef.current.uniforms.uTransition.value < 0.999) {
        sharedWireMatRef.current.uniforms.uTransition.value = THREE.MathUtils.damp(
          sharedWireMatRef.current.uniforms.uTransition.value,
          1.0,
          18,
          dtReal
        );
      }
      if (sharedXrayMatRef.current && sharedXrayMatRef.current.uniforms.uTransition.value < 0.999) {
        sharedXrayMatRef.current.uniforms.uTransition.value = THREE.MathUtils.damp(
          sharedXrayMatRef.current.uniforms.uTransition.value,
          1.0,
          18,
          dtReal
        );
      }

      if (afterburnerGroupRef.current?.visible) {
        const tAb = simTimeRef.current;
        if (afterburnerCoreMatRef.current) {
          afterburnerCoreMatRef.current.uniforms.uTime.value = tAb;
          afterburnerCoreMatRef.current.uniforms.uFlowSpeed.value = shaderFlowSpd;
        }
        if (afterburnerMantleMatRef.current) {
          afterburnerMantleMatRef.current.uniforms.uTime.value = tAb;
          afterburnerMantleMatRef.current.uniforms.uFlowSpeed.value = shaderFlowSpd;
        }
        if (afterburnerThroatMatRef.current) {
          afterburnerThroatMatRef.current.uniforms.uTime.value = tAb;
        }
        if (afterburnerLightRef.current) {
          const baseInt = afterburnerLightRef.current.userData.baseIntensity ?? 2.2;
          const shimmer = 0.92 + 0.08 * Math.sin(tAb * 37.0) * Math.cos(tAb * 23.0);
          afterburnerLightRef.current.intensity = baseInt * shimmer;
        }
      }

      // Update Volumetric Smoke Streamlines / Unsteady Wake Shader Uniforms purely on GPU
      if (smokeShaderMatRef.current && smokeRibbonMeshRef.current) {
        smokeRibbonMeshRef.current.visible = curParams.show_streamlines;
        if (curParams.show_streamlines) {
          smokeShaderMatRef.current.uniforms.uTime.value = simTimeRef.current;
          smokeShaderMatRef.current.uniforms.uFlowSpeed.value = Math.min(7.5, Math.max(1.2, vInfTunnel * 2.5));
          smokeShaderMatRef.current.uniforms.uSmokeDensity.value = Math.min(
            1.15,
            0.35 + curParams.smoke_density * 0.55
          );
          smokeShaderMatRef.current.uniforms.uUnsteady.value = smokeUnsteadyRef.current ? 1.0 : 0.0;
        }
      }

      // Update Lagrangian PIV Tracer Particles against server-baked Eulerian grid (skip GPU upload when paused & clean)
      if (pivLinesRef.current && pivShaderMatRef.current) {
        pivLinesRef.current.visible = curParams.show_particles;
        if (curParams.show_particles && pivStateRef.current.count > 0 && ff && frame && (!paused || pivDirtyRef.current)) {
          pivDirtyRef.current = false;
          const pState = pivStateRef.current;
          const activeCount = pState.count;
          const geo = pivLinesRef.current.geometry;
          const posAttr = geo.attributes.position as THREE.BufferAttribute;
          const alphaAttr = geo.attributes.aAlpha as THREE.BufferAttribute;
          const colAttr = geo.attributes.aColor as THREE.BufferAttribute;
          const posArr = posAttr.array as Float32Array;
          const alphaArr = alphaAttr.array as Float32Array;
          const colArr = colAttr.array as Float32Array;

          pivShaderMatRef.current.uniforms.uOpacity.value = Math.min(
            1.0,
            0.48 + curParams.smoke_density * 0.42
          );

          const dtPiv = paused ? 0 : Math.min(0.04, dtReal * 1.35);
          const streakScale = 0.085 + 0.045 * Math.min(2.2, vInfTunnel / 1.2);
          const spanTotal = Math.max(4.0, frame.xRecycle - frame.xSpawn);

          for (let i = 0; i < activeCount; i++) {
            let px = pState.x[i];
            let py = pState.y[i];
            let pz = pState.z[i];

            if (!paused) {
              stepParticleOnGridRK2(
                px,
                py,
                pz,
                ff.grid,
                dtPiv,
                frame.dsMax,
                _scratchPos,
                _scratchVel
              );
              px = _scratchPos.x;
              py = _scratchPos.y;
              pz = _scratchPos.z;
              pState.age[i] += dtPiv;
            } else {
              sampleEulerianGrid(ff.grid, px, py, pz, _scratchVel);
            }

            if (
              px > frame.xRecycle ||
              px < frame.xSpawn - 2.0 ||
              Math.abs(py - frame.yMid) > frame.yHalf * 2.8 ||
              Math.abs(pz) > frame.zHalf * 2.2
            ) {
              const isInner = pState.innerFlag[i] === 1;
              const yScale = isInner ? 0.65 : 1.05;
              const zScale = isInner ? 0.72 : 1.05;
              const rx = frame.xSpawn;
              let ry = frame.yMid + (Math.random() * 2 - 1) * frame.yHalf * yScale;
              const rz = (Math.random() * 2 - 1) * frame.zHalf * zScale;
              if (sampleEulerianSdfDist(ff.grid, rx, ry, rz) <= 0.12) {
                ry = frame.yMid + (ry >= frame.yMid ? 1 : -1) * Math.max(0.8, frame.yHalf);
              }
              px = rx;
              py = ry;
              pz = rz;
              pState.age[i] = 0;
            }

            pState.x[i] = px;
            pState.y[i] = py;
            pState.z[i] = pz;

            const tailLen = Math.min(0.95, Math.max(0.08, _scratchVel.speed * streakScale));
            const invS = _scratchVel.speed > 1e-4 ? 1 / _scratchVel.speed : 1;
            const tailX = px - _scratchVel.u * invS * tailLen;
            const tailY = py - _scratchVel.v * invS * tailLen;
            const tailZ = pz - _scratchVel.w * invS * tailLen;

            const lifeIn = Math.min(1.0, Math.max(0.0, (px - frame.xSpawn) / (0.12 * spanTotal)));
            const lifeOut = Math.min(1.0, Math.max(0.0, (frame.xRecycle - px) / (0.15 * spanTotal)));
            const headAlpha = Math.min(lifeIn, lifeOut);

            computeFlowColorRGB(
              _scratchVel.pressureCoeffClamped,
              _scratchVel.vorticity,
              _scratchVel.isSeparated,
              'piv',
              _tmpRgb
            );

            const vTail = i * 2;
            const vHead = vTail + 1;
            posArr[vTail * 3] = tailX;
            posArr[vTail * 3 + 1] = tailY;
            posArr[vTail * 3 + 2] = tailZ;
            posArr[vHead * 3] = px;
            posArr[vHead * 3 + 1] = py;
            posArr[vHead * 3 + 2] = pz;

            alphaArr[vTail] = 0.0;
            alphaArr[vHead] = headAlpha;

            colArr[vTail * 3] = _tmpRgb[0] * 0.6;
            colArr[vTail * 3 + 1] = _tmpRgb[1] * 0.6;
            colArr[vTail * 3 + 2] = _tmpRgb[2] * 0.6;
            colArr[vHead * 3] = _tmpRgb[0];
            colArr[vHead * 3 + 1] = _tmpRgb[1];
            colArr[vHead * 3 + 2] = _tmpRgb[2];
          }

          posAttr.needsUpdate = true;
          alphaAttr.needsUpdate = true;
          colAttr.needsUpdate = true;
          geo.setDrawRange(0, activeCount * 2);
        }
      }

      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const handleResize = () => {
      if (!mount || !renderer || !camera) return;
      const w = mount.clientWidth;
      const h = mount.clientHeight;
      if (w === 0 || h === 0) return;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    handleResize();
    const resizeObserver = new ResizeObserver(handleResize);
    resizeObserver.observe(mount);
    window.addEventListener('resize', handleResize);

    return () => {
      resizeObserver.disconnect();
      window.removeEventListener('resize', handleResize);
      renderer.domElement.removeEventListener('webglcontextlost', handleContextLost, false);
      if (animFrameIdRef.current) cancelAnimationFrame(animFrameIdRef.current);
      if (envTex) envTex.dispose();
      smokeGeo.dispose();
      smokeMat.dispose();
      pivGeo.dispose();
      pivMat.dispose();
      unitConeGeo.dispose();
      primaryShockMat.dispose();
      wingShockMat.dispose();
      vaporGeo.dispose();
      vaporMat.dispose();
      abCoreGeo.dispose();
      abMantleGeo.dispose();
      abThroatGeo.dispose();
      abCoreMat.dispose();
      abMantleMat.dispose();
      abThroatMat.dispose();
      sharedHeatmapMat.dispose();
      sharedWireMat.dispose();
      sharedXrayMat.dispose();
      sharedHeatmapMatRef.current = null;
      sharedWireMatRef.current = null;
      sharedXrayMatRef.current = null;
      controls.dispose();
      renderer.dispose();
      rendererRef.current = null;
      mount.innerHTML = '';
    };
  }, []);

  // Dynamic 3D GLB & Server-Side Procedural Mesh Loading
  useEffect(() => {
    if (!aircraftGroupRef.current || webglUnavailable) return;
    const aircraftGroup = aircraftGroupRef.current;
    const ac = new AbortController();
    let cancelled = false;

    if (glbRootRef.current) {
      aircraftGroup.remove(glbRootRef.current);
      if (isGlbCustomRef.current) {
        disposeThreeGroupResources(glbRootRef.current, {
          disposeGeometries: false,
          disposeMaterials: true,
          disposeTextures: false,
        });
      } else {
        restoreOriginalGlbMaterials(glbRootRef.current);
      }
      glbRootRef.current = null;
      isGlbCustomRef.current = false;
    }
    if (proceduralMeshRef.current) {
      aircraftGroup.remove(proceduralMeshRef.current);
      disposeThreeGroupResources(proceduralMeshRef.current, {
        disposeGeometries: true,
        disposeMaterials: true,
        disposeTextures: false,
      });
      proceduralMeshRef.current = null;
    }

    setModelLoading(true);
    setLoadProgress(0);
    setLoadError(null);

    const customAsset = customGlbAssetRef.current;

    if (params.modelType === 'custom_glb' && customAsset) {
      const { root } = buildOrientedCustomGlbRoot(
        customAsset,
        Boolean(params.customGlbFlipNose),
        params.customGlbYawDeg ?? 0
      );
      glbRootRef.current = root;
      isGlbCustomRef.current = true;
      aircraftGroup.add(root);
      aircraftGroup.updateMatrixWorld(true);

      setSurfaceVersion((v) => v + 1);
      setModelLoading(false);

      return () => {
        cancelled = true;
        ac.abort();
      };
    }

    const loadProceduralFallback = () => {
      void fetchProceduralMesh(
        {
          modelType: params.modelType,
          flapsDeg: params.flaps_deg,
          aoaDeg: 0,
          airspeedKts: params.airspeed_kts,
          liftForceN: telemetryRef.current.lift_N,
          normalizeToTunnel: true,
          customAirfoilCoords: customAirfoilCoordsRef.current,
        },
        ac.signal
      )
        .then((meshData) => {
          if (cancelled || !aircraftGroupRef.current) return;
          proceduralExhaustRef.current = meshData.exhaustPoints ?? null;
          const procGroup = buildThreeGroupFromProceduralMesh(meshData, params.modelType);
          proceduralMeshRef.current = procGroup;
          aircraftGroupRef.current.add(procGroup);
          aircraftGroupRef.current.updateMatrixWorld(true);
          setSurfaceVersion((v) => v + 1);
          setModelLoading(false);
        })
        .catch((err) => {
          if (cancelled || ac.signal.aborted) return;
          console.error('Failed to fetch procedural 3D mesh from server:', err);
          setLoadError('Could not load 3D mesh');
          setModelLoading(false);
        });
    };

    const isGlbAvailable = !!GLB_MODEL_REGISTRY[params.modelType];

    if (isGlbAvailable) {
      loadGlbAircraftModel(params.modelType, (pct) => {
        if (!cancelled) setLoadProgress(pct);
      })
        .then(({ root }) => {
          if (cancelled || !aircraftGroupRef.current) return;
          proceduralExhaustRef.current = null;
          glbRootRef.current = root;
          isGlbCustomRef.current = false;
          aircraftGroupRef.current.add(root);
          aircraftGroupRef.current.updateMatrixWorld(true);

          setSurfaceVersion((v) => v + 1);
          setModelLoading(false);
        })
        .catch((err) => {
          if (cancelled) return;
          console.error('Failed to load GLB model, falling back to procedural:', err);
          setLoadError('Falling back to procedural mesh');
          loadProceduralFallback();
        });
    } else {
      loadProceduralFallback();
    }

    return () => {
      cancelled = true;
      ac.abort();
    };
  }, [
    params.modelType,
    params.flaps_deg,
    params.customAirfoilVersion,
    params.customGlbVersion,
    params.customGlbFlipNose,
    params.customGlbYawDeg,
    params.flowDomainVersion,
    customGlbAsset,
    webglUnavailable,
  ]);

  // Update Dynamic Aircraft Pitch (AoA)
  useEffect(() => {
    if (!aircraftGroupRef.current) return;
    const pitchRad = (params.angle_of_attack * Math.PI) / 180;
    aircraftGroupRef.current.rotation.z = -pitchRad;
  }, [params.angle_of_attack, telemetry.isStalled]);

  // Update Shading Mode (PBR, Wireframe, Server CFD Heatmap, X-Ray) with instant shared materials
  useEffect(() => {
    const root = glbRootRef.current || proceduralMeshRef.current;
    if (!root) return;

    const isFreshModeSwitch = prevShadingRef.current !== activeShading;
    prevShadingRef.current = activeShading;

    if (activeShading === 'cfdHeatmap') {
      if (!telemetrySynced && !isFreshModeSwitch) {
        return undefined;
      }
      const ac = new AbortController();
      const reqId = ++heatmapReqIdRef.current;
      setIsHeatmapUpdating(true);
      void applyRemoteCfdPressureHeatmap(
        root,
        {
          modelType: params.modelType,
          aoaDeg: params.angle_of_attack,
          airspeed_kts: params.airspeed_kts,
          mach: telemetry.mach,
          cl: telemetry.cl,
          cd: telemetry.cd,
          flapsDeg: params.flaps_deg,
          isStalled: telemetry.isStalled,
          colorFormat: 'u8',
        },
        ac.signal,
        sharedHeatmapMatRef.current ?? undefined
      )
        .catch(() => {
          // ignore aborted requests
        })
        .finally(() => {
          if (heatmapReqIdRef.current === reqId) {
            setIsHeatmapUpdating(false);
          }
        });

      return () => {
        ac.abort();
      };
    }

    heatmapReqIdRef.current++;
    setIsHeatmapUpdating(false);

    if (activeShading === 'wireframe') {
      const wireMat = sharedWireMatRef.current;
      if (wireMat) {
        if (isFreshModeSwitch) wireMat.uniforms.uTransition.value = 0.18;
        applyWireframeShading(root, true, wireMat);
      } else {
        applyWireframeShading(root, true);
      }
    } else if (activeShading === 'xray') {
      const xrayMat = sharedXrayMatRef.current;
      if (xrayMat) {
        if (isFreshModeSwitch) xrayMat.uniforms.uTransition.value = 0.18;
        applySharedMaterialMode(root, xrayMat);
      }
    } else {
      restoreOriginalGlbMaterials(root);
    }
  }, [
    activeShading,
    telemetrySynced,
    params.modelType,
    params.angle_of_attack,
    params.airspeed_kts,
    params.flaps_deg,
    telemetry.mach,
    telemetry.cl,
    telemetry.cd,
    telemetry.isStalled,
    surfaceVersion,
  ]);

  // Update Refractive Schlieren Mach Shockwave Cones & Transonic Prandtl-Glauert Vapor Collar
  useEffect(() => {
    const primaryMesh = machConeMeshRef.current;
    const wingMesh = machWingConeMeshRef.current;
    const vaporMesh = machVaporMeshRef.current;
    const primaryMat = machShockMatRef.current;
    const wingMat = machWingMatRef.current;
    const vaporMat = machVaporMatRef.current;
    if (!primaryMesh || !wingMesh || !vaporMesh || !primaryMat || !wingMat || !vaporMat) return;

    const showWaves = params.show_shockwaves;
    const mach = telemetry.mach;
    const isSupersonic = showWaves && mach >= 1.0;
    const isTransonicVapor = showWaves && mach >= 0.92 && mach <= 1.28;

    primaryMesh.visible = isSupersonic;
    wingMesh.visible = isSupersonic;
    vaporMesh.visible = isTransonicVapor;

    if (!isSupersonic && !isTransonicVapor) return;

    const bounds = flowFieldRef.current?.meta.modelBounds;
    const noseX = flowFieldRef.current?.meta.noseX ?? bounds?.minX ?? -6.2;
    const bodyLen = bounds?.lengthX ?? 12.0;
    const centerY = bounds?.center.y ?? 0;

    const aoaRad = (params.angle_of_attack * Math.PI) / 180;
    const cosA = Math.cos(aoaRad);
    const sinA = Math.sin(aoaRad);

    const bodyToWorld = (bx: number, by: number): [number, number] => [
      bx * cosA + by * sinA,
      -bx * sinA + by * cosA,
    ];

    if (isSupersonic) {
      const safeMach = Math.max(1.005, mach);
      const mu = Math.asin(1 / safeMach);
      const tanMu = Math.max(0.18, Math.tan(mu));
      const maxTunnelRadius = 11.5;

      const primaryLen = Math.min(18.0, maxTunnelRadius / tanMu);
      const primaryRadius = primaryLen * tanMu;
      const [wNoseX, wNoseY] = bodyToWorld(noseX, centerY);
      primaryMesh.position.set(wNoseX, wNoseY, 0);
      primaryMesh.scale.set(primaryLen, primaryRadius, primaryRadius);
      primaryMat.uniforms.uMach.value = mach;

      // Secondary oblique shock anchored at mid-fuselage / wing leading root
      const aftBodyX = noseX + bodyLen * 0.36;
      const [wAftX, wAftY] = bodyToWorld(aftBodyX, centerY);
      const wingLen = Math.min(13.5, (maxTunnelRadius * 0.85) / tanMu);
      const wingRadius = wingLen * tanMu;
      wingMesh.position.set(wAftX, wAftY, 0);
      wingMesh.scale.set(wingLen, wingRadius, wingRadius);
      wingMat.uniforms.uMach.value = mach;
      wingMat.uniforms.uIntensity.value = Math.min(0.55, 0.25 + (mach - 1.0) * 0.35);
    }

    if (isTransonicVapor) {
      const vaporProgress = Math.sin(((mach - 0.92) / 0.36) * Math.PI);
      const vaporAlpha = Math.max(0, Math.min(0.52, vaporProgress * 0.52));
      const vaporBodyX = noseX + bodyLen * 0.42;
      const [wVapX, wVapY] = bodyToWorld(vaporBodyX, centerY);
      const vaporLen = Math.max(3.6, bodyLen * 0.42);
      const vaporRadius = Math.max(2.6, vaporLen * 0.95);
      vaporMesh.position.set(wVapX, wVapY, 0);
      vaporMesh.scale.set(vaporLen, vaporRadius, vaporRadius);
      vaporMat.uniforms.uVaporAlpha.value = vaporAlpha;
    }
  }, [telemetry.mach, params.show_shockwaves, params.modelType, params.angle_of_attack, surfaceVersion, flowMetaVersion]);

  // Update Volumetric Mach-Diamond Afterburner Plumes strictly for built-in supersonic jets (F-22 & Concorde)
  useEffect(() => {
    const abGroup = afterburnerGroupRef.current;
    const nozzles = afterburnerNozzlesRef.current;
    const coreMat = afterburnerCoreMatRef.current;
    const mantleMat = afterburnerMantleMatRef.current;
    const throatMat = afterburnerThroatMatRef.current;
    const abLight = afterburnerLightRef.current;
    if (!abGroup || nozzles.length === 0 || !coreMat || !mantleMat || !throatMat) return;

    const isBuiltInJet = params.modelType === 'f22' || params.modelType === 'concorde';
    const config = AIRCRAFT_MODELS[params.modelType];
    const active = isBuiltInJet && config.supersonicCapable && params.airspeed_kts >= 460;
    abGroup.visible = active;
    if (!active) {
      if (abLight) abLight.intensity = 0;
      return;
    }

    const throttle = Math.max(0.12, Math.min(1.0, (params.airspeed_kts - 450) / 850));
    const machBoost = Math.max(0, Math.min(0.6, (telemetry.mach - 0.85) * 0.45));
    const diamondCount = 4.2 + throttle * 2.4 + machBoost * 1.5;

    coreMat.uniforms.uThrottle.value = throttle;
    coreMat.uniforms.uDiamondCount.value = diamondCount;
    mantleMat.uniforms.uThrottle.value = throttle;
    throatMat.uniforms.uThrottle.value = throttle;

    interface NozzleSpec {
      x: number;
      y: number;
      z: number;
      ry: number;
      rz: number;
      len: number;
    }

    let specs: NozzleSpec[] = [];
    const procPts = proceduralMeshRef.current ? proceduralExhaustRef.current : null;
    if (procPts && procPts.length > 0) {
      const baseLen = (params.modelType === 'f22' ? 2.5 : 2.2) + throttle * 1.9;
      specs = procPts.slice(0, MAX_AFTERBURNER_NOZZLES).map((pt) => ({
        x: pt.x,
        y: pt.y,
        z: pt.z,
        ry: params.modelType === 'f22' ? 0.16 : 0.11,
        rz: params.modelType === 'f22' ? 0.22 : 0.11,
        len: baseLen,
      }));
    } else if (params.modelType === 'f22') {
      // Exact calibrated twin F119 2D thrust-vectoring nozzle exits on f22_raptor.glb
      const plumeLen = 2.6 + throttle * 2.1 + machBoost * 0.9;
      specs = [
        { x: 5.62, y: -0.285, z: -0.342, ry: 0.105, rz: 0.205, len: plumeLen },
        { x: 5.62, y: -0.285, z: 0.342, ry: 0.105, rz: 0.205, len: plumeLen },
      ];
    } else {
      // Exact calibrated 4 underwing Olympus 593 engine nozzles on concorde_free_with_interior.glb
      const plumeLen = 2.0 + throttle * 1.85 + machBoost * 0.75;
      specs = [
        { x: 4.20, y: -0.495, z: -0.91, ry: 0.088, rz: 0.088, len: plumeLen },
        { x: 4.20, y: -0.495, z: -0.69, ry: 0.088, rz: 0.088, len: plumeLen },
        { x: 4.20, y: -0.495, z: 0.69, ry: 0.088, rz: 0.088, len: plumeLen },
        { x: 4.20, y: -0.495, z: 0.91, ry: 0.088, rz: 0.088, len: plumeLen },
      ];
    }

    let avgX = 0;
    let avgY = 0;
    for (let i = 0; i < MAX_AFTERBURNER_NOZZLES; i++) {
      const rig = nozzles[i];
      const spec = specs[i];
      if (!spec) {
        rig.root.visible = false;
        continue;
      }
      rig.root.visible = true;
      rig.root.position.set(spec.x, spec.y, spec.z);
      rig.coreMesh.scale.set(spec.len, spec.ry, spec.rz);
      rig.mantleMesh.scale.set(spec.len * 1.24, spec.ry * 1.48, spec.rz * 1.48);
      rig.throatMesh.position.set(0.02, 0, 0);
      rig.throatMesh.scale.set(1, spec.ry * 0.92, spec.rz * 0.92);
      avgX += spec.x;
      avgY += spec.y;
    }

    if (abLight && specs.length > 0) {
      avgX /= specs.length;
      avgY /= specs.length;
      abLight.position.set(avgX + 0.65, avgY, 0);
      const baseIntensity = 1.6 + throttle * 2.4;
      abLight.userData.baseIntensity = baseIntensity;
      abLight.intensity = baseIntensity;
    }
  }, [params.modelType, params.airspeed_kts, telemetry.mach, surfaceVersion]);

  // Update Force Vectors Overlay
  useEffect(() => {
    if (!forceVectorsGroupRef.current) return;
    updateAeroForceVectors(
      forceVectorsGroupRef.current,
      telemetry.lift_N,
      telemetry.drag_N,
      params.angle_of_attack,
      params.show_pressure_vectors,
      { cl: telemetry.cl, cd: telemetry.cd }
    );
  }, [telemetry.lift_N, telemetry.drag_N, telemetry.cl, telemetry.cd, params.angle_of_attack, params.show_pressure_vectors]);

  // Phase 4: Update Engineering Annotations (Stagnation, x_tr, x_sep, Bound Vortex Filaments, Downwash Vectors)
  useEffect(() => {
    const bodyGrp = bodyAnnotationsGroupRef.current;
    const worldGrp = worldAnnotationsGroupRef.current;
    if (!bodyGrp || !worldGrp) return;

    const disposeGroup = (grp: THREE.Group) => {
      grp.traverse((obj) => {
        if ((obj as THREE.Mesh).geometry) (obj as THREE.Mesh).geometry.dispose();
        const mat = (obj as THREE.Mesh).material;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else if (mat) mat.dispose();
      });
      grp.clear();
    };

    disposeGroup(bodyGrp);
    disposeGroup(worldGrp);

    const anyEnabled =
      params.show_stagnation_annotation ||
      params.show_transition_annotation ||
      params.show_separation_annotation ||
      params.show_vortex_filaments ||
      params.show_downwash_vectors;

    if (!anyEnabled) return;

    const ff = flowFieldRef.current;
    const halfSpan = ff?.meta.halfSpan ?? 6.0;
    const isWingOnly =
      params.modelType === 'naca0012' ||
      params.modelType === 'naca2412' ||
      params.modelType === 'validation_wing' ||
      params.modelType === 'custom_airfoil';
    const refZ = isWingOnly ? 0 : halfSpan * 0.42;
    const sec = ff?.meta.referenceSpanSection ?? {
      leX: -3.0,
      teX: 3.0,
      quarterChordX: -1.5,
      chord: 6.0,
      yMid: 0,
      thickness: 0.45,
    };

    const chord = Math.max(0.6, sec.chord);
    const wingYTop = sec.yMid + Math.max(0.18, sec.thickness * 0.52);
    const spanLimit = Math.max(1.0, halfSpan * 0.92);
    const aoaRad = (params.angle_of_attack * Math.PI) / 180;

    // 1. Stagnation Point Marker (Body-fixed)
    if (params.show_stagnation_annotation) {
      const stagX = sec.leX + telemetry.stagnationXc * chord;
      const stagY = sec.yMid - Math.sin(aoaRad) * Math.max(0.12, sec.thickness * 0.25);
      const stagZPositions = isWingOnly ? [0] : [-refZ, 0, refZ];
      const stagMat = new THREE.MeshBasicMaterial({ color: 0xf59e0b });
      const ringMat = new THREE.MeshBasicMaterial({
        color: 0xfde047,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.85,
      });

      for (const zPos of stagZPositions) {
        const sGeo = new THREE.SphereGeometry(0.14, 16, 12);
        const sMesh = new THREE.Mesh(sGeo, stagMat);
        sMesh.position.set(stagX, stagY, zPos);
        bodyGrp.add(sMesh);

        const rGeo = new THREE.RingGeometry(0.2, 0.27, 24);
        rGeo.rotateY(Math.PI / 2);
        const rMesh = new THREE.Mesh(rGeo, ringMat);
        rMesh.position.set(stagX - 0.04, stagY, zPos);
        bodyGrp.add(rMesh);
      }
    }

    // 2. Boundary-Layer Transition Line x_tr/c (Body-fixed)
    if (params.show_transition_annotation) {
      const trX = sec.leX + telemetry.xTransitionUpper * chord;
      const trGeo = new THREE.CylinderGeometry(0.035, 0.035, spanLimit * 2, 10);
      trGeo.rotateX(Math.PI / 2);
      const trMat = new THREE.MeshBasicMaterial({
        color: 0x10b981,
        transparent: true,
        opacity: 0.9,
      });
      const trMesh = new THREE.Mesh(trGeo, trMat);
      trMesh.position.set(trX, wingYTop, 0);
      bodyGrp.add(trMesh);
    }

    // 3. Boundary-Layer Separation Onset Line x_sep/c (Body-fixed)
    if (params.show_separation_annotation && telemetry.xSeparationUpper < 0.995) {
      const sepX = sec.leX + telemetry.xSeparationUpper * chord;
      const sepGeo = new THREE.CylinderGeometry(0.045, 0.045, spanLimit * 2, 10);
      sepGeo.rotateX(Math.PI / 2);
      const sepMat = new THREE.MeshBasicMaterial({
        color: 0xef4444,
        transparent: true,
        opacity: 0.95,
      });
      const sepMesh = new THREE.Mesh(sepGeo, sepMat);
      sepMesh.position.set(sepX, wingYTop + 0.04, 0);
      bodyGrp.add(sepMesh);
    }

    // 4. Quarter-Chord Bound Vortex Filament & Trailing Horseshoe Legs
    if (params.show_vortex_filaments) {
      const boundGeo = new THREE.CylinderGeometry(0.06, 0.06, spanLimit * 2, 14);
      boundGeo.rotateX(Math.PI / 2);
      const boundMat = new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.9,
      });
      const boundMesh = new THREE.Mesh(boundGeo, boundMat);
      boundMesh.position.set(sec.quarterChordX, sec.yMid, 0);
      bodyGrp.add(boundMesh);

      // Trailing tip horseshoe filaments in world wake
      const tipMat = new THREE.MeshBasicMaterial({
        color: 0x0ea5e9,
        transparent: true,
        opacity: 0.72,
      });
      const teWorldX = sec.quarterChordX * Math.cos(aoaRad) + chord * 0.75 * Math.cos(aoaRad);
      const teWorldY = sec.yMid - chord * 0.75 * Math.sin(aoaRad);
      for (const tipSign of [-1, 1]) {
        const legLen = 11.0;
        const legGeo = new THREE.CylinderGeometry(0.04, 0.025, legLen, 10);
        legGeo.rotateZ(-Math.PI / 2);
        const legMesh = new THREE.Mesh(legGeo, tipMat);
        const epsRad = (telemetry.downwashAngle_deg * Math.PI) / 180;
        legMesh.rotation.z = -epsRad * 0.5;
        legMesh.position.set(
          teWorldX + legLen * 0.5 - 0.5,
          teWorldY - Math.sin(epsRad * 0.5) * legLen * 0.5,
          tipSign * spanLimit
        );
        worldGrp.add(legMesh);
      }
    }

    // 5. Trefftz Downwash Velocity Vectors behind Trailing Edge (World-space)
    if (params.show_downwash_vectors) {
      const epsRad = (telemetry.downwashAngle_deg * Math.PI) / 180;
      const dir = new THREE.Vector3(Math.cos(epsRad), -Math.sin(epsRad), 0).normalize();
      const arrowLen = Math.max(1.2, Math.min(3.2, 1.4 + Math.abs(telemetry.cl) * 1.1));
      const teWorldX = sec.teX * Math.cos(aoaRad) + sec.yMid * Math.sin(aoaRad) + 0.7;
      const teWorldY = -sec.teX * Math.sin(aoaRad) + sec.yMid * Math.cos(aoaRad);

      const zStations = isWingOnly
        ? [-spanLimit * 0.65, 0, spanLimit * 0.65]
        : [-spanLimit * 0.75, -spanLimit * 0.38, 0, spanLimit * 0.38, spanLimit * 0.75];

      for (const zPos of zStations) {
        const arrow = new THREE.ArrowHelper(
          dir,
          new THREE.Vector3(teWorldX, teWorldY, zPos),
          arrowLen,
          0x22d3ee,
          0.38,
          0.2
        );
        worldGrp.add(arrow);
      }
    }
  }, [
    params.show_stagnation_annotation,
    params.show_transition_annotation,
    params.show_separation_annotation,
    params.show_vortex_filaments,
    params.show_downwash_vectors,
    params.modelType,
    params.angle_of_attack,
    telemetry.stagnationXc,
    telemetry.xTransitionUpper,
    telemetry.xSeparationUpper,
    telemetry.downwashAngle_deg,
    telemetry.cl,
    surfaceVersion,
    flowMetaVersion,
  ]);



  // Local client-only update for Smoke Density & Streamline/Quiver visibility (zero server calls)
  useEffect(() => {
    if (smokeRibbonMeshRef.current) {
      smokeRibbonMeshRef.current.visible = params.show_streamlines;
      if (params.show_streamlines && smokeFilamentsRef.current.length > 0) {
        packSmokeFilamentsToMesh(
          smokeRibbonMeshRef.current,
          smokeFilamentsRef.current,
          params.viscosity,
          params.smoke_density
        );
      }
    }
    if (quiverGroupRef.current) {
      quiverGroupRef.current.visible = params.show_quiver;
    }
  }, [params.smoke_density, params.show_streamlines, params.show_quiver, params.viscosity]);

  // Local client-only PIV Particle re-seeding & count adjustments against cached Eulerian grid (zero server calls)
  useEffect(() => {
    const pivLines = pivLinesRef.current;
    const res = flowFieldRef.current;
    if (!pivLines) return;
    pivLines.visible = params.show_particles;
    if (!params.show_particles) {
      pivStateRef.current.count = 0;
      pivLines.geometry.setDrawRange(0, 0);
      return;
    }
    if (!res) return;

    const targetCount = Math.min(
      MAX_PIV_PARTICLES,
      Math.max(20, Math.round(params.particle_count ?? 480))
    );
    const sig = `${params.modelType}|${params.flowDomainVersion ?? 0}|${params.rake_spread ?? 1.0}|${targetCount}|${customGlbAsset?.geometryHash ?? ''}`;
    const pState = pivStateRef.current;
    if (pState.count !== targetCount || pivSeedSignatureRef.current !== sig) {
      pivSeedSignatureRef.current = sig;
      const frame = res.meta.emitterFrame;
      const inletX = frame.xSpawn;
      const modelStartX = Math.max(inletX + 1.0, res.meta.modelBounds.minX - 0.5);
      const fillSpan = Math.max(2.0, modelStartX - inletX);
      for (let i = 0; i < targetCount; i++) {
        const isInner = i < Math.round(targetCount * 0.65);
        const yScale = isInner ? 0.65 : 1.05;
        const zScale = isInner ? 0.72 : 1.05;
        const rx = inletX + Math.random() * fillSpan;
        let ry = frame.yMid + (Math.random() * 2 - 1) * frame.yHalf * yScale;
        const rz = (Math.random() * 2 - 1) * frame.zHalf * zScale;
        if (sampleEulerianSdfDist(res.grid, rx, ry, rz) <= 0.14) {
          ry = frame.yMid + (ry >= frame.yMid ? 1 : -1) * Math.max(0.8, frame.yHalf);
        }
        pState.x[i] = rx;
        pState.y[i] = ry;
        pState.z[i] = rz;
        pState.age[i] = Math.random() * 2.0;
        pState.innerFlag[i] = isInner ? 1 : 0;
      }
      pState.count = targetCount;
      pivDirtyRef.current = true;
    }
  }, [
    params.show_particles,
    params.particle_count,
    params.modelType,
    params.flowDomainVersion,
    params.rake_spread,
    customGlbAsset,
    flowMetaVersion,
  ]);

  // Consolidated Server-Side 3D Flow Field Fetch (runs strictly on converged telemetry & physics/domain changes)
  useEffect(() => {
    if (!telemetrySynced) return;

    const physicsKey = [
      params.modelType,
      params.angle_of_attack.toFixed(2),
      params.airspeed_kts.toFixed(1),
      params.altitude_ft.toFixed(0),
      params.flaps_deg.toFixed(1),
      params.viscosity.toFixed(3),
      (params.rake_spread ?? 1.0).toFixed(2),
      (params.layer_gap ?? 0.55).toFixed(2),
      (params.streamline_resolution ?? 1.0).toFixed(2),
      params.streamline_count ?? 18,
      params.flowDomainVersion ?? 0,
      params.customAirfoilVersion ?? 0,
      params.customGlbVersion ?? 0,
      params.customGlbFlipNose ? '1' : '0',
      (params.customGlbYawDeg ?? 0).toFixed(1),
      telemetry.cl.toFixed(3),
      telemetry.cd.toFixed(3),
      telemetry.mach.toFixed(3),
      telemetry.isStalled ? '1' : '0',
      surfaceVersion,
      customGlbAsset?.geometryHash ?? '',
    ].join('|');

    const curFf = flowFieldRef.current;
    const needsStreamlinesBake =
      params.show_streamlines && (!curFf || curFf.meta.streamlines.length === 0);

    if (
      curFf &&
      lastFlowPhysicsKeyRef.current === physicsKey &&
      !needsStreamlinesBake
    ) {
      return;
    }

    const ac = new AbortController();
    const reqId = ++flowReqIdRef.current;
    setIsFlowUpdating(true);

    void fetchFlowField3D(
      {
        modelType: params.modelType,
        aoaDeg: params.angle_of_attack,
        airspeed_kts: params.airspeed_kts,
        mach: telemetry.mach,
        altitude_ft: params.altitude_ft,
        flapsDeg: params.flaps_deg,
        viscosity: params.viscosity,
        isStalled: telemetry.isStalled,
        cl: telemetry.cl,
        cd: telemetry.cd,
        timeSec: 0,
        rakeSpread: params.rake_spread ?? 1.0,
        layerGap: params.layer_gap ?? 1.1,
        streamlineResolution: params.streamline_resolution ?? 1.0,
        streamlineCount: params.streamline_count,
        smokeDensity: params.smoke_density,
        includeStreamlines: params.show_streamlines,
        includeQuiver: true,
        unifiedRake: false,
        geometryHash:
          params.modelType === 'custom_glb' ? customGlbAsset?.geometryHash ?? null : null,
        flipNose: Boolean(params.customGlbFlipNose),
        yawDeg: params.customGlbYawDeg ?? 0,
        customAirfoilCoords:
          params.modelType === 'custom_airfoil' ? customAirfoilCoords : null,
        calibration:
          params.modelType === 'custom_glb' ? customGlbAsset?.calibration ?? null : null,
      },
      ac.signal
    )
      .then((res) => {
        if (ac.signal.aborted) return;
        lastFlowPhysicsKeyRef.current = physicsKey;
        flowFieldRef.current = res;
        smokeUnsteadyRef.current = res.meta.isUnsteady;
        onFlowProfileChangeRef.current?.(res.meta.flowProfile);
        setFlowMetaVersion((v) => v + 1);

        // 1. Pack Streamlines returned by server into GPU ribbon buffer
        if (paramsRef.current.show_streamlines && smokeRibbonMeshRef.current) {
          const filaments: UnsteadyFilamentState[] = [];
          for (const s of res.meta.streamlines) {
            if (!s.points || s.points.length < 2) continue;
            const p0 = s.points[0];
            filaments.push({
              seed: { x: p0.x, y: p0.y, z: p0.z, role: s.role },
              nodes: s.points.slice(0, MAX_NODES_PER_FILAMENT).map((pt) => ({
                x: pt.x,
                y: pt.y,
                z: pt.z,
                speed: pt.speed,
                cp: pt.pressureCoeffClamped,
                vorticity: pt.vorticity,
                isSeparated: pt.isSeparated,
              })),
            });
          }
          smokeFilamentsRef.current = filaments;
          packSmokeFilamentsToMesh(
            smokeRibbonMeshRef.current,
            filaments,
            paramsRef.current.viscosity,
            paramsRef.current.smoke_density
          );
          smokeRibbonMeshRef.current.visible = true;
        }

        // 2. Build 3D Quiver Arrows from server vectors (prebuild for 0ms toggle)
        const qGroup = quiverGroupRef.current;
        if (qGroup) {
          qGroup.traverse((obj) => {
            if ((obj as THREE.LineSegments).isLineSegments) {
              (obj as THREE.LineSegments).geometry.dispose();
              const m = (obj as THREE.LineSegments).material;
              if (Array.isArray(m)) m.forEach((x) => x.dispose());
              else m.dispose();
            }
          });
          qGroup.clear();
        }
        if (qGroup && res.meta.quiverVectors.length > 0) {
          const positions: number[] = [];
          const colors: number[] = [];
          const tmpSample: GridSampleOut = {
            u: 1,
            v: 0,
            w: 0,
            speed: 1,
            pressureCoeffClamped: 0,
            vorticity: 0,
            isSeparated: false,
            sdfDist: 10,
          };
          for (const qv of res.meta.quiverVectors) {
            const s = qv.speed || 1;
            const len = Math.min(1.6, 0.45 + s * 0.42);
            const nx = (qv.u / s) * len;
            const ny = (qv.v / s) * len;
            const nz = (qv.w / s) * len;
            positions.push(qv.x, qv.y, qv.z, qv.x + nx, qv.y + ny, qv.z + nz);

            sampleEulerianGrid(res.grid, qv.x, qv.y, qv.z, tmpSample);
            let r = 0.22;
            let gCol = 0.74;
            let b = 0.97;
            if (tmpSample.isSeparated) {
              r = 0.94;
              gCol = 0.27;
              b = 0.27;
            } else if (tmpSample.pressureCoeffClamped < -0.5) {
              r = 0.14;
              gCol = 0.68;
              b = 0.98;
            } else if (tmpSample.pressureCoeffClamped > 0.2) {
              r = 0.96;
              gCol = 0.72;
              b = 0.16;
            } else {
              r = 0.2;
              gCol = 0.83;
              b = 0.6;
            }
            colors.push(r * 0.4, gCol * 0.4, b * 0.4, r, gCol, b);
          }
          const geo = new THREE.BufferGeometry();
          geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
          geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
          const mat = new THREE.LineBasicMaterial({
            vertexColors: true,
            transparent: true,
            opacity: 0.75,
          });
          qGroup.add(new THREE.LineSegments(geo, mat));
          qGroup.visible = paramsRef.current.show_quiver;
        }
      })
      .catch(() => {
        // ignore aborted requests
      })
      .finally(() => {
        if (flowReqIdRef.current === reqId) {
          setIsFlowUpdating(false);
        }
      });

    return () => {
      ac.abort();
    };
  }, [
    telemetrySynced,
    params.show_streamlines,
    params.modelType,
    params.angle_of_attack,
    params.airspeed_kts,
    params.altitude_ft,
    params.flaps_deg,
    params.viscosity,
    params.rake_spread,
    params.layer_gap,
    params.streamline_resolution,
    params.streamline_count,
    params.flowDomainVersion,
    params.customAirfoilVersion,
    params.customGlbVersion,
    params.customGlbFlipNose,
    params.customGlbYawDeg,
    telemetry.cl,
    telemetry.cd,
    telemetry.mach,
    telemetry.isStalled,
    surfaceVersion,
    customGlbAsset,
    customAirfoilCoords,
  ]);

  // Camera Presets
  const setCameraPreset = (preset: 'iso' | 'side' | 'top' | 'front' | 'chase') => {
    setActivePreset(preset);
    setIsAutoOrbit(false);
    if (!cameraRef.current || !controlsRef.current) return;

    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    ctrl.target.set(0, 0, 0);

    switch (preset) {
      case 'iso':
        cam.position.set(-15, 7.5, 15);
        break;
      case 'side':
        cam.position.set(0, 1, 18);
        break;
      case 'top':
        cam.position.set(0, 22, 0.001);
        break;
      case 'front':
        cam.position.set(-18, 1, 0);
        break;
      case 'chase':
        cam.position.set(18, 4, 0);
        break;
    }
    ctrl.update();
  };

  // Snapshot
  const handleTakeSnapshot = () => {
    if (!rendererRef.current || !sceneRef.current || !cameraRef.current) return;
    rendererRef.current.render(sceneRef.current, cameraRef.current);
    const dataUrl = rendererRef.current.domElement.toDataURL('image/png');
    const a = document.createElement('a');
    a.href = dataUrl;
    a.download = `aeromatrix-${params.modelType}-vortex-flow-${Date.now()}.png`;
    a.click();
  };

  const currentMeta = GLB_MODEL_REGISTRY[params.modelType];

  return (
    <div className="relative w-full h-full min-h-[220px] sm:min-h-[360px] lg:min-h-[420px] rounded-xl overflow-hidden border border-[var(--border)] bg-[#0D1114] shadow-[var(--shadow-tech)] flex flex-col group select-none">
      {/* Three.js Canvas Container */}
      <div ref={mountRef} className="w-full h-full touch-none cursor-grab active:cursor-grabbing" />

      {/* WebGL2 Unavailable Fallback Overlay */}
      {webglUnavailable && (
        <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#0D1114]/95 gap-4 z-30 p-6 text-center">
          <Warning weight="duotone" className="w-10 h-10 text-amber-400" />
          <div className="max-w-md flex flex-col gap-1.5">
            <h3 className="text-sm font-bold text-white">Hardware WebGL2 Unavailable</h3>
            <p className="text-xs text-slate-400 leading-relaxed">
              Your browser or GPU driver could not initialize a WebGL2 context. Use the built-in Software 3D Canvas engine for full aerodynamic simulation.
            </p>
          </div>
          {onFallbackToCanvas && (
            <button
              onClick={onFallbackToCanvas}
              className="px-4 py-2 rounded-lg bg-[#1769AA] hover:bg-[#1e7bc4] text-white font-semibold text-xs transition-colors"
            >
              Switch to Canvas 3D Engine
            </button>
          )}
        </div>
      )}

      {/* Model Loading Spinner / Progress */}
      {modelLoading && !webglUnavailable && (
        <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#0D1114]/90 gap-3.5 z-20">
          <div className="w-12 h-12 rounded-full border-2 border-slate-700 border-t-[#38bdf8] animate-spin" />
          <div className="flex flex-col items-center gap-1.5">
            <span className="text-sm font-semibold text-slate-100 font-mono">
              Loading {currentMeta ? currentMeta.name : '3D CAD Model'} · {loadProgress}%
            </span>
            <div className="w-48 h-1.5 rounded-full bg-[#151A1E] overflow-hidden border border-slate-700">
              <div
                className="h-full bg-[#1769AA] transition-all duration-200"
                style={{ width: `${Math.max(8, loadProgress)}%` }}
              />
            </div>
            <span className="text-[11px] text-slate-400 font-mono">
              {currentMeta ? `${currentMeta.fileSizeLabel} · ${currentMeta.meshCountLabel}` : 'Building vertex flow field'}
            </span>
          </div>
        </div>
      )}

      {isEffectBusy && (
        <div
          role="status"
          aria-live="polite"
          className="absolute top-3 left-1/2 -translate-x-1/2 z-20 pointer-events-none flex items-center gap-2 px-3 py-1.5 rounded-lg bg-[#151A1E]/95 border border-[#38BDF8]/50 shadow-lg text-xs font-mono text-sky-200 whitespace-nowrap"
        >
          <span className="w-3.5 h-3.5 rounded-full border-2 border-slate-600 border-t-[#38BDF8] animate-spin shrink-0" />
          <span>{processingLabel}</span>
        </div>
      )}

      {loadError && !modelLoading && (
        <div className="absolute top-14 left-1/2 -translate-x-1/2 px-3 py-1 rounded-lg bg-[#151A1E] border border-amber-500/40 text-amber-300 text-[11px] font-mono z-10 pointer-events-none">
          {loadError}
        </div>
      )}

      {/* Top Header Overlay (Solid #151A1E surface, zero backdrop-blur over WebGL) */}
      <div className="absolute top-2.5 left-2.5 right-2.5 flex items-start justify-between gap-2 pointer-events-none z-10">
        <div className="flex flex-col items-start gap-1.5 min-w-0">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 bg-[#151A1E]/95 px-2.5 sm:px-3 py-1 sm:py-1.5 rounded-lg border border-slate-700/80 pointer-events-auto text-[11px] sm:text-xs">
            <span className="font-semibold text-slate-100">
              {params.modelType === 'custom_glb' && customGlbAsset
                ? `${customGlbAsset.fileName.replace(/\.glb$/i, '')} (${formatModelClassLabel(customGlbAsset.calibration.modelClass)})`
                : currentMeta
                  ? currentMeta.name
                  : AIRCRAFT_MODELS[params.modelType].name}
            </span>
            <span className="text-slate-500" aria-hidden="true">·</span>
            <span className="sm:hidden text-[10px] font-mono text-sky-300">
              Reduced-Order Biot–Savart VLM
            </span>
            <span className="hidden sm:inline text-[11px] font-mono text-sky-300">
              Reduced-Order Biot–Savart Vortex-Lattice &amp; Approximate SDF Model
            </span>
            {telemetry.isStalled && (
              <>
                <span className="text-slate-500" aria-hidden="true">·</span>
                <span className="text-[10px] sm:text-[11px] font-bold text-red-400 flex items-center gap-1 whitespace-nowrap shrink-0">
                  <Warning weight="duotone" className="w-3.5 h-3.5" />
                  STALL
                </span>
              </>
            )}
          </div>

          {/* Floating Spatial Force Readout (stacks cleanly below header badge) */}
          {params.show_pressure_vectors && (
            <div className="flex flex-col gap-0.5 sm:gap-1 font-mono tabular-nums text-[10px] sm:text-[11px] bg-[#151A1E]/92 px-2 sm:px-3 py-1.5 sm:py-2 rounded-lg border border-slate-700/80">
              <div className="flex items-center justify-between gap-2.5 sm:gap-3 text-emerald-300">
                <span>LIFT</span>
                <span className="font-semibold">{(telemetry.lift_N / 1000).toFixed(1)} kN</span>
              </div>
              <div className="flex items-center justify-between gap-2.5 sm:gap-3 text-amber-300">
                <span>DRAG</span>
                <span className="font-semibold">{(telemetry.drag_N / 1000).toFixed(1)} kN</span>
              </div>
              <div className="flex items-center justify-between gap-2.5 sm:gap-3 text-sky-300">
                <span>L/D</span>
                <span className="font-semibold">{telemetry.ldRatio.toFixed(2)}</span>
              </div>
            </div>
          )}
        </div>

        {/* Top-Right Quick Action Toolbar */}
        <div className="flex items-center gap-1 sm:gap-1.5 pointer-events-auto shrink-0">
          {onOpenModelInspector && (
            <button
              onClick={onOpenModelInspector}
              className="p-1.5 sm:px-3 sm:py-1.5 rounded-lg bg-[#151A1E]/95 hover:bg-slate-800 border border-slate-700/80 text-slate-100 text-xs font-medium transition-colors flex items-center gap-1.5 whitespace-nowrap shrink-0"
              title="Open 3D CAD Asset Inspector"
            >
              <Cube weight="duotone" className="w-4 h-4 text-sky-400" />
              <span className="hidden sm:inline">3D Inspector</span>
            </button>
          )}

          <button
            onClick={handleTakeSnapshot}
            className="p-2 rounded-lg bg-[#151A1E]/95 hover:bg-slate-800 border border-slate-700/80 text-slate-200 hover:text-white transition-colors"
            title="Save CFD PNG Snapshot"
          >
            <Camera weight="duotone" className="w-4 h-4 text-sky-400" />
          </button>

          <div className="flex items-center bg-[#151A1E]/95 p-0.5 rounded-lg border border-slate-700/80">
            <button
              onClick={() => onParamChange('audio_enabled', !params.audio_enabled)}
              className="p-1.5 rounded-md text-slate-300 hover:text-white hover:bg-slate-800 transition-colors"
              title={params.audio_enabled ? 'Mute Wind Sound' : 'Enable Wind Audio'}
            >
              {params.audio_enabled ? (
                <SpeakerHigh weight="duotone" className="w-4 h-4 text-sky-400" />
              ) : (
                <SpeakerSlash weight="duotone" className="w-4 h-4" />
              )}
            </button>

            {onFallbackToCanvas && (
              <button
                onClick={onFallbackToCanvas}
                className="px-2.5 py-1 text-[11px] font-medium text-slate-300 hover:text-white transition-colors border-l border-slate-700/80 ml-0.5 whitespace-nowrap shrink-0"
                title="Switch to Canvas 3D Engine"
              >
                Canvas 3D
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Bottom Floating Controls Dock */}
      <div className="absolute bottom-2 left-2 right-2 flex flex-col gap-1.5 pointer-events-none z-10">

        <div className="flex flex-wrap items-center justify-between gap-1.5">
          {/* Camera Presets & Turntable */}
          <div className="flex items-center gap-0.5 sm:gap-1 bg-[#151A1E]/95 p-0.5 sm:p-1 rounded-lg border border-slate-700/80 pointer-events-auto max-w-full overflow-x-auto">
            {(['iso', 'side', 'top', 'front', 'chase'] as const).map((p) => (
              <button
                key={p}
                onClick={() => setCameraPreset(p)}
                className={`px-1.5 sm:px-2.5 py-1 rounded-md text-[10px] sm:text-xs font-medium capitalize transition-colors whitespace-nowrap shrink-0 ${
                  activePreset === p && !isAutoOrbit
                    ? 'bg-[#1769AA] text-white'
                    : 'text-slate-300 hover:text-white hover:bg-slate-800/70'
                }`}
              >
                {p}
              </button>
            ))}

            <div className="w-px h-3.5 bg-slate-700 mx-0.5 shrink-0" />

            <button
              onClick={() => setIsAutoOrbit(!isAutoOrbit)}
              className={`px-1.5 sm:px-2.5 py-1 rounded-md text-[10px] sm:text-xs font-medium flex items-center gap-1 transition-colors whitespace-nowrap shrink-0 ${
                isAutoOrbit
                  ? 'bg-[#1769AA] text-white'
                  : 'text-slate-300 hover:text-white hover:bg-slate-800/70'
              }`}
              title="Toggle 360 Turntable Orbit"
            >
              <ArrowsClockwise weight="bold" className={`w-3.5 h-3.5 ${isAutoOrbit ? 'animate-spin' : ''}`} />
              <span className="hidden sm:inline">Orbit</span>
            </button>
          </div>

          {/* Shading & Heatmap Overlays */}
          <div className="flex items-center gap-0.5 sm:gap-1 bg-[#151A1E]/95 p-0.5 sm:p-1 rounded-lg border border-slate-700/80 pointer-events-auto max-w-full overflow-x-auto">
            {(
              [
                { id: 'pbr', label: 'PBR' },
                { id: 'cfdHeatmap', label: 'CFD Heat' },
                { id: 'wireframe', label: 'Wire' },
                { id: 'xray', label: 'X-Ray' },
              ] as const
            ).map((s) => (
              <button
                key={s.id}
                onClick={() => onParamChange('renderShading', s.id)}
                className={`px-1.5 sm:px-2.5 py-1 rounded-md text-[10px] sm:text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer flex items-center gap-1.5 ${
                  activeShading === s.id
                    ? 'bg-[#1769AA] text-white'
                    : 'text-slate-300 hover:text-white hover:bg-slate-800/70'
                }`}
              >
                {s.id === 'cfdHeatmap' && isHeatmapUpdating && (
                  <span className="w-2.5 h-2.5 rounded-full border-[1.5px] border-white/40 border-t-white animate-spin shrink-0" />
                )}
                <span>{s.label}</span>
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* CFD Pressure Heatmap Legend Overlay */}
      {activeShading === 'cfdHeatmap' && (
        <div className="absolute top-14 right-3 pointer-events-none z-10 bg-[#151A1E]/95 px-3 py-2 rounded-lg border border-slate-700/80 flex flex-col gap-1 text-[10px] font-mono">
          <span className="text-slate-200 font-semibold tracking-wider">Cp PRESSURE COEFFICIENT</span>
          <div className="w-32 h-2 rounded-full bg-gradient-to-r from-blue-600 via-cyan-400 via-emerald-400 via-amber-400 to-red-600 border border-slate-700" />
          <div className="flex justify-between text-slate-300">
            <span>-2.5</span>
            <span>0</span>
            <span>+1.0</span>
          </div>
        </div>
      )}
    </div>
  );
};
