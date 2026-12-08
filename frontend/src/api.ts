export const API_URL: string = import.meta.env.VITE_API_URL ?? ''

export type ModelKey = 'e1' | 'e3'
export type Mode = 'compare' | 'single'

export interface Limits {
  max_upload_mb: number
  max_side: number
  conf_range: [number, number]
  default_conf: number
  clip_limit_range: [number, number]
  tiles: number[]
}

export interface Health {
  status: 'ok' | 'degraded'
  models: { key: ModelKey; label: string; path: string; loaded: boolean }[]
  clahe: { clip_limit: number; tile: number; status: string }
  limits: Limits
}

export interface MetricSummary {
  experiment: string
  n_seeds: number
  map50_mean: number
  map50_std: number | null
  map50_95_mean: number
  map50_95_std: number | null
}

export interface Summary {
  available: boolean
  baseline: MetricSummary | null
  clahe: MetricSummary | null
  map50_difference: number | null
  map50_95_difference: number | null
}

export interface Example {
  name: string
  url: string
}

export interface Detection {
  id: number
  box: [number, number, number, number]
  confidence: number
}

export interface DetectionResult {
  label: string
  model: ModelKey
  preprocess: 'raw' | 'clahe'
  image: string
  detections: Detection[]
  count: number
  timing_ms: { preprocess: number; inference: number }
  histogram: { before: number[]; after: number[] }
}

export interface DetectResponse {
  width: number
  height: number
  clip_limit: number
  tile: number
  conf: number
  results: DetectionResult[]
}

export interface DetectParams {
  mode: Mode
  model: ModelKey
  useClahe: boolean
  conf: number
  clipLimit: number
  tile: number
}

async function parse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Server membalas ${res.status}.`)
  }
  return res.json() as Promise<T>
}

export const assetUrl = (path: string) => `${API_URL}${path}`

export async function getHealth(): Promise<Health> {
  return parse<Health>(await fetch(`${API_URL}/api/health`))
}

export async function getSummary(): Promise<Summary> {
  return parse<Summary>(await fetch(`${API_URL}/api/summary`))
}

export async function getExamples(): Promise<Example[]> {
  return parse<Example[]>(await fetch(`${API_URL}/api/examples`))
}

export async function fetchExampleFile(example: Example): Promise<File> {
  const res = await fetch(assetUrl(example.url))
  if (!res.ok) throw new Error('Contoh citra gagal dimuat.')
  const blob = await res.blob()
  return new File([blob], example.name, { type: blob.type || 'image/jpeg' })
}

export async function detect(image: File, params: DetectParams, signal?: AbortSignal): Promise<DetectResponse> {
  const form = new FormData()
  form.append('file', image)
  form.append('mode', params.mode)
  form.append('model', params.model)
  form.append('use_clahe', String(params.useClahe))
  form.append('conf', params.conf.toFixed(2))
  form.append('clip_limit', params.clipLimit.toFixed(1))
  form.append('tile', String(params.tile))
  return parse<DetectResponse>(await fetch(`${API_URL}/api/detect`, { method: 'POST', body: form, signal }))
}
