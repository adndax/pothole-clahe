import { useId, useState } from 'react'
import type { DetectionResult } from '../api'

interface Props {
  result: DetectionResult
  width: number
  height: number
}

function BoxOverlay({ result, width, height, activeId, onActive }: Props & { activeId: number | null; onActive: (id: number | null) => void }) {
  const fontSize = Math.max(width, height) / 42
  const stroke = Math.max(width, height) / 320
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="absolute inset-0 h-full w-full" aria-hidden="true">
      {result.detections.map((detection) => {
        const [x1, y1, x2, y2] = detection.box
        const active = detection.id === activeId
        const dimmed = activeId !== null && !active
        const label = detection.confidence.toFixed(2)
        const labelWidth = fontSize * 0.62 * label.length + fontSize * 0.6
        const labelY = y1 - fontSize * 1.3 < 0 ? y1 : y1 - fontSize * 1.3
        return (
          <g key={detection.id} onMouseEnter={() => onActive(detection.id)} onMouseLeave={() => onActive(null)} opacity={dimmed ? 0.35 : 1}>
            <rect
              x={x1}
              y={y1}
              width={x2 - x1}
              height={y2 - y1}
              fill={active ? 'rgba(31, 111, 209, 0.18)' : 'transparent'}
              stroke="#1f6fd1"
              strokeWidth={active ? stroke * 1.8 : stroke}
            />
            <rect x={x1} y={labelY} width={labelWidth} height={fontSize * 1.3} fill="#1f6fd1" />
            <text x={x1 + fontSize * 0.3} y={labelY + fontSize * 1.0} fill="white" fontSize={fontSize} fontWeight={600}>
              {label}
            </text>
          </g>
        )
      })}
    </svg>
  )
}

export default function ResultCard({ result, width, height }: Props) {
  const [activeId, setActiveId] = useState<number | null>(null)
  const [tableOpen, setTableOpen] = useState(false)
  const tableId = useId()
  const total = result.timing_ms.preprocess + result.timing_ms.inference
  const alt = `${result.label}: ${result.count === 0 ? 'tidak ada lubang terdeteksi' : `${result.count} lubang terdeteksi`}`

  return (
    <article className="flex flex-col rounded-lg border border-slate-200 bg-white">
      <header className="flex flex-wrap items-center justify-between gap-2 px-4 py-3">
        <h3 className="text-sm font-semibold text-slate-900">{result.label}</h3>
        <span className={`rounded-full px-3 py-0.5 text-sm ${result.count ? 'bg-accent text-white' : 'bg-slate-100 text-slate-600'}`}>
          {result.count} lubang
        </span>
      </header>

      <div className="relative bg-slate-900" style={{ aspectRatio: `${width} / ${height}` }}>
        <img src={`data:image/jpeg;base64,${result.image}`} alt={alt} className="absolute inset-0 h-full w-full" />
        <BoxOverlay result={result} width={width} height={height} activeId={activeId} onActive={setActiveId} />
      </div>

      <div className="space-y-3 px-4 py-3 text-sm">
        <p className="text-slate-500">
          Waktu proses <span className="font-semibold tabular-nums text-slate-900">{total.toFixed(0)} ms</span>
          <span className="tabular-nums">
            {' '}
            (praproses {result.timing_ms.preprocess.toFixed(0)} ms, inferensi {result.timing_ms.inference.toFixed(0)} ms)
          </span>
        </p>

        {result.count === 0 ? (
          <p className="rounded-lg bg-slate-50 px-3 py-2 text-slate-600">Tidak ada lubang terdeteksi.</p>
        ) : (
          <div>
            <button
              type="button"
              aria-expanded={tableOpen}
              aria-controls={tableId}
              onClick={() => setTableOpen((open) => !open)}
              className="text-accent hover:underline focus-visible:outline-2 focus-visible:outline-accent"
            >
              {tableOpen ? 'Sembunyikan' : 'Tampilkan'} tabel deteksi
            </button>
            {tableOpen && (
              <table id={tableId} className="mt-2 w-full text-left tabular-nums">
                <thead className="text-xs text-slate-500">
                  <tr>
                    <th className="py-1 font-normal">#</th>
                    <th className="py-1 font-normal">Confidence</th>
                    <th className="py-1 font-normal">Posisi (x, y)</th>
                    <th className="py-1 font-normal">Ukuran (px)</th>
                  </tr>
                </thead>
                <tbody>
                  {result.detections.map((detection) => {
                    const [x1, y1, x2, y2] = detection.box
                    const active = detection.id === activeId
                    return (
                      <tr
                        key={detection.id}
                        tabIndex={0}
                        onMouseEnter={() => setActiveId(detection.id)}
                        onMouseLeave={() => setActiveId(null)}
                        onFocus={() => setActiveId(detection.id)}
                        onBlur={() => setActiveId(null)}
                        className={`border-t border-slate-100 outline-none ${active ? 'bg-accent-soft' : ''}`}
                      >
                        <td className="py-1.5">{detection.id}</td>
                        <td className="py-1.5">{detection.confidence.toFixed(2)}</td>
                        <td className="py-1.5">
                          {Math.round(x1)}, {Math.round(y1)}
                        </td>
                        <td className="py-1.5">
                          {Math.round(x2 - x1)} × {Math.round(y2 - y1)}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            )}
          </div>
        )}
      </div>
    </article>
  )
}

export function ResultSkeleton({ label }: { label: string }) {
  return (
    <article aria-busy="true" className="rounded-lg border border-slate-200 bg-white">
      <header className="px-4 py-3 text-sm font-semibold text-slate-900">{label}</header>
      <div className="aspect-square animate-pulse bg-slate-200" />
      <div className="space-y-2 px-4 py-3">
        <div className="h-4 w-2/3 animate-pulse rounded bg-slate-200" />
        <div className="h-4 w-1/3 animate-pulse rounded bg-slate-200" />
      </div>
    </article>
  )
}
