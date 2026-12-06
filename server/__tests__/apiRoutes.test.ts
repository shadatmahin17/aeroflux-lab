import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { AddressInfo } from 'node:net';
import type { Server } from 'node:http';
import { createApp } from '../app.ts';
import { validateRawTriangleSoup } from '../geometry/meshValidator.ts';
import {
  packHeatmapRequestBinary,
  unpackFlowField3DBinary,
  unpackHeatmapColorsBinary,
  unpackHeatmapColorsAnyBinary,
} from '../../src/shared/cfdContracts.ts';

describe('Server Express 3D CFD API & Mesh Validation', () => {
  let server: Server;
  let baseUrl = '';

  beforeAll(async () => {
    const app = createApp();
    await new Promise<void>((resolve) => {
      server = app.listen(0, '127.0.0.1', () => {
        const addr = server.address() as AddressInfo;
        baseUrl = `http://127.0.0.1:${addr.port}/api/cfd/3d`;
        resolve();
      });
    });
  });

  afterAll(async () => {
    await new Promise<void>((resolve, reject) => {
      server.close((err) => (err ? reject(err) : resolve()));
    });
  });

  it('serves health check and rejects malformed/out-of-range inputs with HTTP 400', async () => {
    const healthRes = await fetch(`${baseUrl}/health`);
    expect(healthRes.status).toBe(200);
    const health = await healthRes.json();
    expect(health.ok).toBe(true);

    const badRes = await fetch(`${baseUrl}/solve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        modelType: 'unknown_aircraft',
        angle_of_attack: 5,
        airspeed_kts: 200,
        altitude_ft: 1000,
      }),
    });
    expect(badRes.status).toBe(400);

    const rangeRes = await fetch(`${baseUrl}/solve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        modelType: 'f22',
        angle_of_attack: 95,
        airspeed_kts: 200,
        altitude_ft: 1000,
      }),
    });
    expect(rangeRes.status).toBe(400);
  });

  it('solves 3D aerodynamic telemetry, polars, Cp stations, envelope, benchmark match & learning modules', async () => {
    const solveRes = await fetch(`${baseUrl}/solve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        modelType: 'validation_wing',
        angle_of_attack: 5,
        airspeed_kts: 100,
        altitude_ft: 0,
        flaps_deg: 0,
        includeSweeps: true,
      }),
    });
    expect(solveRes.status).toBe(200);
    const solve = await solveRes.json();
    expect(solve.telemetry.aspectRatio).toBeCloseTo(6.0, 2);
    expect(solve.polarSweep.length).toBeGreaterThan(10);
    expect(solve.cpStations.length).toBeGreaterThan(20);

    const envRes = await fetch(`${baseUrl}/envelope`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        modelType: 'f22',
        angle_of_attack: 5,
        airspeed_kts: 350,
        altitude_ft: 10000,
        flaps_deg: 0,
      }),
    });
    expect(envRes.status).toBe(200);
    const env = await envRes.json();
    expect(env.cells.length).toBeGreaterThan(0);

    const learnRes = await fetch(`${baseUrl}/learning-eval`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        module: 'atmosphere',
        altitude_m: 11000,
        velocity_ms: 250,
        chord_m: 3.0,
      }),
    });
    expect(learnRes.status).toBe(200);
    const learn = await learnRes.json();
    expect(learn.atmosphere.temperature_K).toBeCloseTo(216.65, 2);
  });

  it('packs binary AF3D flow-field, procedural mesh DTO, AFHC heatmap colors, and PDF report', async () => {
    const flowRes = await fetch(`${baseUrl}/flow-field`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        modelType: 'validation_wing',
        aoaDeg: 5,
        airspeed_kts: 180,
        mach: 0.27,
        altitude_ft: 0,
        flapsDeg: 0,
        viscosity: 0.25,
        isStalled: false,
        cl: 0.45,
        cd: 0.02,
        includeStreamlines: true,
        includeQuiver: true,
      }),
    });
    expect(flowRes.status).toBe(200);
    const ab = await flowRes.arrayBuffer();
    const unpacked = unpackFlowField3DBinary(ab);
    expect(unpacked.meta.gridHeader.nx).toBe(56);
    expect(unpacked.meta.streamlines.length).toBeGreaterThan(10);
    expect(unpacked.grid.data.length).toBe(56 * 28 * 36 * 7);

    const meshRes = await fetch(`${baseUrl}/procedural-mesh`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        modelType: 'validation_wing',
        flapsDeg: 0,
        aoaDeg: 5,
        airspeedKts: 180,
      }),
    });
    expect(meshRes.status).toBe(200);
    const meshDto = await meshRes.json();
    expect(meshDto.vertices.length).toBeGreaterThan(50);
    expect(meshDto.faces.length).toBeGreaterThan(20);

    const hmReq = packHeatmapRequestBinary(
      {
        modelType: 'validation_wing',
        aoaDeg: 5,
        mach: 0.27,
        airspeed_kts: 180,
        flapsDeg: 0,
        cl: 0.45,
        cd: 0.02,
        isStalled: false,
        vertexCount: 3,
      },
      new Float32Array([0, 0.2, 0, -0.5, 0.1, 0, 0.5, -0.1, 0]),
      new Float32Array([0, 1, 0, 0, 1, 0, 0, -1, 0])
    );
    const hmRes = await fetch(`${baseUrl}/surface-heatmap`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: hmReq,
    });
    expect(hmRes.status).toBe(200);
    const colors = unpackHeatmapColorsBinary(await hmRes.arrayBuffer());
    expect(colors.length).toBe(9);

    const reportRes = await fetch(`${baseUrl}/report`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        format: 'pdf',
        modelType: 'f22',
        params: {
          modelType: 'f22',
          angle_of_attack: 5,
          airspeed_kts: 350,
          altitude_ft: 9843,
          flaps_deg: 0,
        },
      }),
    });
    expect(reportRes.status).toBe(200);
    expect(reportRes.headers.get('content-type')).toContain('application/pdf');
    const pdfBuf = new Uint8Array(await reportRes.arrayBuffer());
    expect(new TextDecoder().decode(pdfBuf.slice(0, 5))).toBe('%PDF-');
  });

  it('detects degenerate triangles, disconnected components, and non-manifold edges via server meshValidator', () => {
    const positions = new Float32Array([
      0, 0, 0,
      1, 0, 0,
      0, 1, 0,
      0, 0, 1,
      0, -1, 0,
      50, 50, 50,
      51, 50, 50,
      50, 51, 50,
    ]);
    const indices = new Uint32Array([
      0, 1, 2,
      0, 1, 3,
      0, 1, 4,
      0, 0, 1,
      5, 6, 7,
    ]);

    const report = validateRawTriangleSoup(positions, indices);
    expect(report.triangleCount).toBe(5);
    expect(report.degenerateTriangleCount).toBe(1);
    expect(report.nonManifoldEdgeCount).toBeGreaterThanOrEqual(1);
    expect(report.disconnectedComponents).toBe(2);
    expect(report.warnings.length).toBeGreaterThan(0);
  });

  it('supports cached meshKey + compact AFH8 Uint8 heatmap transfers and returns 412 on uncached geometry miss', async () => {
    const missReq = packHeatmapRequestBinary(
      {
        modelType: 'f22',
        aoaDeg: 8,
        mach: 0.45,
        airspeed_kts: 300,
        flapsDeg: 0,
        cl: 0.85,
        cd: 0.05,
        isStalled: false,
        vertexCount: 3,
        meshKey: 'uncached_test_mesh_v1',
        colorFormat: 'u8',
      },
      new Float32Array(0),
      new Float32Array(0)
    );
    const missRes = await fetch(`${baseUrl}/surface-heatmap`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: missReq,
    });
    expect(missRes.status).toBe(412);

    // Upload geometry once (vertex 0: forward stagnation nose, vertex 1: upper wing suction crest, vertex 2: lower compression)
    const seedReq = packHeatmapRequestBinary(
      {
        modelType: 'f22',
        aoaDeg: 8,
        mach: 0.45,
        airspeed_kts: 300,
        flapsDeg: 0,
        cl: 0.95,
        cd: 0.06,
        isStalled: false,
        vertexCount: 3,
        meshKey: 'cached_test_mesh_v1',
        colorFormat: 'u8',
      },
      new Float32Array([-3.0, 0.0, 0.0, -1.8, 0.25, 1.0, -1.2, -0.25, 1.0]),
      new Float32Array([-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0])
    );
    const seedRes = await fetch(`${baseUrl}/surface-heatmap`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: seedReq,
    });
    expect(seedRes.status).toBe(200);
    const seedColors = unpackHeatmapColorsAnyBinary(await seedRes.arrayBuffer());
    expect(seedColors.format).toBe('u8');
    expect(seedColors.data.length).toBe(9);
    // Forward nose stagnation (v0) should be warm red/amber (high R, low B), upper suction crest (v1) cool cyan/blue (higher B than R)
    expect(seedColors.data[0]).toBeGreaterThan(seedColors.data[2]);
    expect(seedColors.data[5]).toBeGreaterThan(seedColors.data[3]);

    // Subsequent AoA update omits vertex buffers using cached meshKey
    const hitReq = packHeatmapRequestBinary(
      {
        modelType: 'f22',
        aoaDeg: 14,
        mach: 0.45,
        airspeed_kts: 300,
        flapsDeg: 0,
        cl: 1.35,
        cd: 0.11,
        isStalled: false,
        vertexCount: 3,
        meshKey: 'cached_test_mesh_v1',
        colorFormat: 'u8',
      },
      new Float32Array(0),
      new Float32Array(0)
    );
    const hitRes = await fetch(`${baseUrl}/surface-heatmap`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: hitReq,
    });
    expect(hitRes.status).toBe(200);
    const hitColors = unpackHeatmapColorsAnyBinary(await hitRes.arrayBuffer());
    expect(hitColors.format).toBe('u8');
    expect(hitColors.data.length).toBe(9);
  });

  it('compresses large /flow-field responses with gzip and preserves Eulerian grid across streamline slider tweaks', async () => {
    const res1 = await fetch(`${baseUrl}/flow-field`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Accept-Encoding': 'gzip',
      },
      body: JSON.stringify({
        modelType: 'naca2412',
        aoaDeg: 6,
        airspeed_kts: 220,
        mach: 0.33,
        altitude_ft: 2000,
        flapsDeg: 0,
        viscosity: 0.2,
        isStalled: false,
        cl: 0.82,
        cd: 0.03,
        streamlineCount: 14,
        layerGap: 0.55,
        includeStreamlines: true,
        includeQuiver: true,
      }),
    });
    expect(res1.status).toBe(200);
    expect(res1.headers.get('content-encoding')).toBe('gzip');
    const u1 = unpackFlowField3DBinary(await res1.arrayBuffer());

    const res2 = await fetch(`${baseUrl}/flow-field`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Accept-Encoding': 'gzip',
      },
      body: JSON.stringify({
        modelType: 'naca2412',
        aoaDeg: 6,
        airspeed_kts: 220,
        mach: 0.33,
        altitude_ft: 2000,
        flapsDeg: 0,
        viscosity: 0.2,
        isStalled: false,
        cl: 0.82,
        cd: 0.03,
        streamlineCount: 28,
        layerGap: 0.75,
        includeStreamlines: true,
        includeQuiver: true,
      }),
    });
    expect(res2.status).toBe(200);
    const u2 = unpackFlowField3DBinary(await res2.arrayBuffer());

    expect(u2.meta.streamlines.length).toBeGreaterThan(u1.meta.streamlines.length);
    // Eulerian grid from tier-1 cache matches identically when only streamline sliders change
    expect(u2.grid.data.length).toBe(u1.grid.data.length);
    expect(u2.grid.data[0]).toBe(u1.grid.data[0]);
    expect(u2.grid.data[12345]).toBe(u1.grid.data[12345]);
  });
});
