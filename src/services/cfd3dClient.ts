import {
  type BenchmarkMatchRequest,
  type BenchmarkMatchResponse,
  type Envelope3DRequest,
  type Envelope3DResponse,
  type FlowField3DRequest,
  type FlowField3DResult,
  type LearningEvalRequest,
  type LearningEvalResponse,
  type MeshAnalyzeResponse,
  type MeshReanalyzeRequest,
  packHeatmapRequestBinary,
  type ProceduralMeshRequest,
  type ProceduralMeshResponse,
  type Report3DRequest,
  type Solve3DRequest,
  type Solve3DResponse,
  type SurfaceHeatmapMeta,
  unpackFlowField3DBinary,
  unpackHeatmapColorsAnyBinary,
  unpackHeatmapColorsBinary,
} from '../shared/cfdContracts';

const API_BASE = '/api/cfd/3d';

export class CfdApiError extends Error {
  public readonly status: number;

  constructor(message: string, status = 500) {
    super(message);
    this.name = 'CfdApiError';
    this.status = status;
  }
}

async function parseErrorResponse(res: Response): Promise<CfdApiError> {
  let msg = `3D CFD server error (HTTP ${res.status})`;
  try {
    const text = await res.text();
    if (text) {
      try {
        const parsed = JSON.parse(text) as { error?: string; message?: string };
        msg = parsed.error || parsed.message || msg;
      } catch {
        msg = text.slice(0, 240);
      }
    }
  } catch {
    // ignore body read failures
  }
  return new CfdApiError(msg, res.status);
}

async function postJson<TReq, TRes>(
  endpoint: string,
  body: TReq,
  signal?: AbortSignal
): Promise<TRes> {
  const res = await fetch(`${API_BASE}${endpoint}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) {
    throw await parseErrorResponse(res);
  }
  return (await res.json()) as TRes;
}

export async function solve3DCfd(
  req: Solve3DRequest,
  signal?: AbortSignal
): Promise<Solve3DResponse> {
  return postJson<Solve3DRequest, Solve3DResponse>('/solve', req, signal);
}

export async function fetchFlightEnvelope(
  req: Envelope3DRequest,
  signal?: AbortSignal
): Promise<Envelope3DResponse> {
  return postJson<Envelope3DRequest, Envelope3DResponse>('/envelope', req, signal);
}

export async function fetchBenchmarkMatch(
  req: BenchmarkMatchRequest,
  signal?: AbortSignal
): Promise<BenchmarkMatchResponse> {
  return postJson<BenchmarkMatchRequest, BenchmarkMatchResponse>('/benchmark-match', req, signal);
}

export async function evaluateLearningLab(
  req: LearningEvalRequest,
  signal?: AbortSignal
): Promise<LearningEvalResponse> {
  return postJson<LearningEvalRequest, LearningEvalResponse>('/learning-eval', req, signal);
}

export async function analyzeGlbMesh(
  buffer: ArrayBuffer,
  fileName: string,
  signal?: AbortSignal
): Promise<MeshAnalyzeResponse> {
  const res = await fetch(`${API_BASE}/mesh-analyze`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/octet-stream',
      'x-filename': fileName,
    },
    body: buffer,
    signal,
  });
  if (!res.ok) {
    throw await parseErrorResponse(res);
  }
  return (await res.json()) as MeshAnalyzeResponse;
}

export async function reanalyzeGlbMesh(
  req: MeshReanalyzeRequest,
  signal?: AbortSignal
): Promise<MeshAnalyzeResponse> {
  return postJson<MeshReanalyzeRequest, MeshAnalyzeResponse>('/mesh-reanalyze', req, signal);
}

export async function fetchProceduralMesh(
  req: ProceduralMeshRequest,
  signal?: AbortSignal
): Promise<ProceduralMeshResponse> {
  return postJson<ProceduralMeshRequest, ProceduralMeshResponse>('/procedural-mesh', req, signal);
}

export async function computeSurfaceHeatmapRemote(
  meta: SurfaceHeatmapMeta,
  positions: Float32Array,
  normals: Float32Array,
  signal?: AbortSignal
): Promise<Float32Array> {
  const payload = packHeatmapRequestBinary(meta, positions, normals);
  const res = await fetch(`${API_BASE}/surface-heatmap`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/octet-stream' },
    body: payload,
    signal,
  });
  if (!res.ok) {
    throw await parseErrorResponse(res);
  }
  const ab = await res.arrayBuffer();
  return unpackHeatmapColorsBinary(ab);
}

const uploadedHeatmapMeshKeys = new Set<string>();

export async function computeSurfaceHeatmapRemoteFast(
  meta: SurfaceHeatmapMeta,
  positions: Float32Array,
  normals: Float32Array,
  signal?: AbortSignal
): Promise<{ format: 'f32' | 'u8'; data: Float32Array | Uint8Array }> {
  const meshKey = meta.meshKey;
  const canSkipGeo = Boolean(meshKey && uploadedHeatmapMeshKeys.has(meshKey));
  const emptyF32 = new Float32Array(0);
  const fastMeta: SurfaceHeatmapMeta = {
    ...meta,
    colorFormat: 'u8',
  };

  const sendRequest = async (withGeometry: boolean) => {
    const payload = packHeatmapRequestBinary(
      fastMeta,
      withGeometry ? positions : emptyF32,
      withGeometry ? normals : emptyF32
    );
    return fetch(`${API_BASE}/surface-heatmap`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: payload,
      signal,
    });
  };

  let res = await sendRequest(!canSkipGeo);
  if (res.status === 412 && canSkipGeo) {
    // Server restarted or evicted LRU geometry cache: transparently upload once
    if (meshKey) uploadedHeatmapMeshKeys.delete(meshKey);
    res = await sendRequest(true);
  }
  if (!res.ok) {
    throw await parseErrorResponse(res);
  }
  if (meshKey) {
    uploadedHeatmapMeshKeys.add(meshKey);
  }
  const ab = await res.arrayBuffer();
  return unpackHeatmapColorsAnyBinary(ab);
}

export async function fetchFlowField3D(
  req: FlowField3DRequest,
  signal?: AbortSignal
): Promise<FlowField3DResult> {
  const res = await fetch(`${API_BASE}/flow-field`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
    signal,
  });
  if (!res.ok) {
    throw await parseErrorResponse(res);
  }
  const ab = await res.arrayBuffer();
  return unpackFlowField3DBinary(ab);
}

function parseContentDispositionFilename(header: string | null, fallback: string): string {
  if (!header) return fallback;
  const match = /filename="([^"]+)"/i.exec(header);
  return match && match[1] ? match[1] : fallback;
}

export async function downloadReport3D(
  req: Report3DRequest,
  signal?: AbortSignal
): Promise<{ fileName: string }> {
  const res = await fetch(`${API_BASE}/report`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
    signal,
  });
  if (!res.ok) {
    throw await parseErrorResponse(res);
  }
  const blob = await res.blob();
  const extMap: Record<Report3DRequest['format'], string> = {
    pdf: 'pdf',
    markdown: 'md',
    json: 'json',
    'telemetry-json': 'json',
    'telemetry-csv': 'csv',
  };
  const fallbackName = `aeromatrix_${req.modelType}_report.${extMap[req.format]}`;
  const fileName = parseContentDispositionFilename(res.headers.get('content-disposition'), fallbackName);

  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.setAttribute('download', fileName);
  link.style.display = 'none';
  document.body.appendChild(link);
  link.click();
  setTimeout(() => {
    link.parentNode?.removeChild(link);
    URL.revokeObjectURL(url);
  }, 2000);

  return { fileName };
}
