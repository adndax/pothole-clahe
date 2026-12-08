import { useEffect, useState } from 'react'
import {
  detect,
  fetchExampleFile,
  getExamples,
  getHealth,
  getSummary,
  type DetectResponse,
  type Example,
  type Health,
  type Summary,
} from './api'
import ControlBar, { type Controls } from './components/ControlBar'
import HistogramChart from './components/HistogramChart'
import ImageInput from './components/ImageInput'
import ResultCard, { ResultSkeleton } from './components/ResultCard'
import SummaryCard from './components/SummaryCard'

const DEBOUNCE_MS = 250
const COMPARE_LABELS = ['Tanpa CLAHE · Model baseline', 'Dengan CLAHE · Model CLAHE']
const BEFORE_COLOR = '#64748b'
const AFTER_COLOR = '#1f6fd1'

function singleLabel(controls: Controls) {
  return `${controls.useClahe ? 'Dengan' : 'Tanpa'} CLAHE · ${controls.model === 'e3' ? 'Model CLAHE' : 'Model baseline'}`
}

export default function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [summary, setSummary] = useState<Summary | null>(null)
  const [examples, setExamples] = useState<Example[]>([])
  const [controls, setControls] = useState<Controls | null>(null)
  const [file, setFile] = useState<File | null>(null)
  const [activeExample, setActiveExample] = useState<string | null>(null)
  const [result, setResult] = useState<DetectResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    getHealth()
      .then((loaded) => {
        setHealth(loaded)
        setControls({
          mode: 'compare',
          model: 'e3',
          useClahe: true,
          conf: loaded.limits.default_conf,
          clipLimit: loaded.clahe.clip_limit,
          tile: loaded.clahe.tile,
        })
      })
      .catch(() => setError('Server API tidak bisa dihubungi. Pastikan backend berjalan di port 8000.'))
    getSummary().then(setSummary).catch(() => setSummary(null))
    getExamples().then(setExamples).catch(() => setExamples([]))
  }, [])

  useEffect(() => {
    if (!file || !controls) return
    const controller = new AbortController()
    const timer = setTimeout(() => {
      setLoading(true)
      detect(file, controls, controller.signal)
        .then((response) => {
          setResult(response)
          setError(null)
        })
        .catch((caught: Error) => {
          if (caught.name === 'AbortError') return
          setResult(null)
          setError(caught.message)
        })
        .finally(() => {
          if (!controller.signal.aborted) setLoading(false)
        })
    }, DEBOUNCE_MS)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [file, controls])

  const chooseFile = (chosen: File) => {
    setActiveExample(null)
    setFile(chosen)
  }

  const chooseExample = (example: Example) => {
    fetchExampleFile(example)
      .then((loaded) => {
        setActiveExample(example.name)
        setFile(loaded)
      })
      .catch((caught: Error) => setError(caught.message))
  }

  const updateControls = (patch: Partial<Controls>) => setControls((current) => (current ? { ...current, ...patch } : current))

  const pendingLabels = controls?.mode === 'single' ? [singleLabel(controls)] : COMPARE_LABELS
  const claheResult = result?.results.find((item) => item.preprocess === 'clahe')
  const histogramSeries = result
    ? [
        { label: 'Sebelum', values: result.results[0].histogram.before, color: BEFORE_COLOR },
        ...(claheResult ? [{ label: 'Sesudah CLAHE', values: claheResult.histogram.after, color: AFTER_COLOR }] : []),
      ]
    : []
  const modelsMissing = health?.models.filter((model) => !model.loaded) ?? []

  return (
    <main className="mx-auto max-w-[1200px] space-y-8 px-4 py-10 text-slate-800 sm:px-6">
      <header>
        <h1 className="text-2xl font-semibold text-slate-900">Deteksi Lubang Jalan Low-Light</h1>
        <p className="mt-2 max-w-3xl text-slate-500">
          Unggah foto jalan malam hari, lalu bandingkan deteksi YOLO11n tanpa dan dengan peningkatan kontras CLAHE.
        </p>
      </header>

      <SummaryCard summary={summary} />

      <div className="space-y-3">
        <ImageInput
          examples={examples}
          fileName={file?.name ?? null}
          activeExample={activeExample}
          maxUploadMb={health?.limits.max_upload_mb ?? 10}
          disabled={loading}
          onFile={chooseFile}
          onExample={chooseExample}
        />
        {error && (
          <p role="alert" className="text-sm text-slate-900">
            <span className="font-semibold">Gagal:</span> {error}
          </p>
        )}
        {!error && modelsMissing.length > 0 && (
          <p className="text-sm text-slate-500">
            Bobot model belum tersedia ({modelsMissing.map((model) => model.path).join(', ')}). Deteksi aktif setelah hasil
            training disalin ke folder tersebut.
          </p>
        )}
      </div>

      {controls && health && (
        <ControlBar
          controls={controls}
          limits={health.limits}
          tunedClahe={{ clipLimit: health.clahe.clip_limit, tile: health.clahe.tile }}
          onChange={updateControls}
        />
      )}

      <section aria-label="Hasil deteksi" aria-live="polite" className="space-y-6">
        {!file && (
          <p className="rounded-lg border border-slate-200 bg-white p-6 text-sm text-slate-500">
            Belum ada foto. Unggah foto jalan atau pilih salah satu contoh di atas untuk melihat hasil deteksi.
          </p>
        )}
        {file && loading && (
          <div className={`grid gap-6 ${pendingLabels.length > 1 ? 'md:grid-cols-2' : 'md:max-w-xl'}`}>
            {pendingLabels.map((label) => (
              <ResultSkeleton key={label} label={label} />
            ))}
          </div>
        )}
        {file && !loading && result && (
          <>
            <div className={`grid gap-6 ${result.results.length > 1 ? 'md:grid-cols-2' : 'md:max-w-xl'}`}>
              {result.results.map((item) => (
                <ResultCard key={`${item.model}-${item.preprocess}`} result={item} width={result.width} height={result.height} />
              ))}
            </div>
            <HistogramChart series={histogramSeries} />
          </>
        )}
      </section>
    </main>
  )
}
