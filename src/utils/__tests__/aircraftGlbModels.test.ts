import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import {
  createAeroForceVectorsGroup,
  disposeThreeGroupResources,
  normalizeAircraftGroupToTunnel,
  optimizeUploadedThreeGroup,
  updateAeroForceVectors,
} from '../aircraftGlbModels';

describe('Client Three.js Geometry & Vector Presentation Utilities', () => {
  it('hides zero-lift arrow, inverts negative lift, and scales 3D force arrows proportionally', () => {
    const group = createAeroForceVectorsGroup();
    const liftArrow = group.getObjectByName('liftArrow') as THREE.ArrowHelper;
    const dragArrow = group.getObjectByName('dragArrow') as THREE.ArrowHelper;
    const resultantArrow = group.getObjectByName('resultantArrow') as THREE.ArrowHelper;

    updateAeroForceVectors(group, 0, 200, 0, true, { cl: 0, cd: 0.007 });
    expect(liftArrow.visible).toBe(false);
    expect(resultantArrow.visible).toBe(false);
    expect(dragArrow.visible).toBe(true);

    updateAeroForceVectors(group, 20000, 2000, 5, true, { cl: 0.5, cd: 0.05 });
    expect(liftArrow.visible).toBe(true);
    expect(resultantArrow.visible).toBe(true);
    const lowLiftY = liftArrow.cone.position.y;

    updateAeroForceVectors(group, 180000, 12000, 10, true, { cl: 1.0, cd: 0.07 });
    const highLiftY = liftArrow.cone.position.y;
    expect(highLiftY).toBeGreaterThan(lowLiftY);

    updateAeroForceVectors(group, -40000, 3000, -6, true, { cl: -0.5, cd: 0.04 });
    expect(liftArrow.visible).toBe(true);
    const quatDir = new THREE.Vector3(0, 1, 0).applyQuaternion(liftArrow.quaternion);
    expect(quatDir.y).toBeLessThan(-0.9);
  });

  it('normalizes arbitrary 3D models to maxDim=10.0 with 35% aerodynamic center at origin', () => {
    const group = new THREE.Group();
    const mesh = new THREE.Mesh(
      new THREE.BoxGeometry(20, 4, 12),
      new THREE.MeshStandardMaterial({ color: 0xffffff })
    );
    mesh.position.set(14, -3, 7);
    group.add(mesh);

    const bounds = normalizeAircraftGroupToTunnel(group, 10.0, 0.35);
    const maxDim = Math.max(bounds.size.x, bounds.size.y, bounds.size.z);
    expect(maxDim).toBeCloseTo(10.0, 4);
    expect(bounds.min.x).toBeCloseTo(-3.5, 4);
    expect(bounds.max.x).toBeCloseTo(6.5, 4);
    expect(0.5 * (bounds.min.y + bounds.max.y)).toBeCloseTo(0, 4);
    expect(0.5 * (bounds.min.z + bounds.max.z)).toBeCloseTo(0, 4);

    disposeThreeGroupResources(group, { disposeGeometries: true, disposeMaterials: true });
  });

  it('optimizes uploaded 3D groups by pruning empty nodes and computing normals/bounds', () => {
    const scene = new THREE.Group();
    const emptyNode = new THREE.Group();
    emptyNode.name = 'EmptyHelper';
    scene.add(emptyNode);

    const geo = new THREE.BoxGeometry(2, 1, 3);
    geo.deleteAttribute('normal');
    const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial());
    scene.add(mesh);

    const stats = optimizeUploadedThreeGroup(scene);
    expect(stats.meshCount).toBe(1);
    expect(stats.triangleCount).toBe(12);
    expect(scene.getObjectByName('EmptyHelper')).toBeUndefined();
    expect(geo.attributes.normal).toBeDefined();
    expect(geo.boundingBox).not.toBeNull();
    expect(geo.boundingSphere).not.toBeNull();

    disposeThreeGroupResources(scene, { disposeGeometries: true, disposeMaterials: true });
  });
});
