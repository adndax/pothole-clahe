import { useState, type MouseEvent } from 'react'

interface Series {
  label: string
  values: number[]
  color: string
}

interface Props {
  series: Series[]
}

const WIDTH = 640
const HEIGHT = 160
const PADDING = { top: 12, right: 12, bottom: 24, left: 12 }

export default function HistogramChart({ series }: Props) {
  const [hoverBin, setHoverBin] = useState<number | null>(null)
  const bins = series[0].values.length
  const peak = Math.max(...series.flatMap((item) => item.values), 1e-6)
  const plotWidth = WIDTH - PADDING.left - PADDING.right
  const plotHeight = HEIGHT - PADDING.top - PADDING.bottom
  const x = (bin: number) => PADDING.left + (bin / (bins - 1)) * plotWidth
  const y = (value: number) => PADDING.top + plotHeight - (value / peak) * plotHeight
  const binWidth = 256 / bins

  const onMove = (event: MouseEvent<SVGSVGElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect()
    const position = ((event.clientX - bounds.left) / bounds.width) * WIDTH
    setHoverBin(Math.min(bins - 1, Math.max(0, Math.round(((position - PADDING.left) / plotWidth) * (bins - 1)))))
  }

  return (
    <section aria-labelledby="histogram-title" className="rounded-lg border border-slate-200 bg-white p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 id="histogram-title" className="text-sm font-semibold text-slate-900">
          Histogram luminance
        </h2>
        <ul className="flex gap-4 text-xs text-slate-600">
          {series.map((item) => (
            <li key={item.label} className="flex items-center gap-1.5">
              <span className="h-0.5 w-4 rounded" style={{ backgroundColor: item.color }} />
              {item.label}
            </li>
          ))}
        </ul>
      </div>
      <div className="relative mt-2">
        <svg
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          className="h-40 w-full"
          role="img"
          aria-label={`Histogram luminance ${bins} bin: ${series.map((item) => item.label).join(' dan ')}`}
          onMouseMove={onMove}
          onMouseLeave={() => setHoverBin(null)}
          preserveAspectRatio="none"
        >
          <line x1={PADDING.left} x2={WIDTH - PADDING.right} y1={y(0)} y2={y(0)} stroke="#e2e8f0" strokeWidth={1} vectorEffect="non-scaling-stroke" />
          {series.map((item) => (
            <polyline
              key={item.label}
              points={item.values.map((value, bin) => `${x(bin)},${y(value)}`).join(' ')}
              fill="none"
              stroke={item.color}
              strokeWidth={2}
              strokeLinejoin="round"
              strokeLinecap="round"
              vectorEffect="non-scaling-stroke"
            />
          ))}
          {hoverBin !== null && (
            <line x1={x(hoverBin)} x2={x(hoverBin)} y1={PADDING.top} y2={y(0)} stroke="#94a3b8" strokeWidth={1} vectorEffect="non-scaling-stroke" />
          )}
        </svg>
        <div className="flex justify-between text-xs tabular-nums text-slate-500">
          <span>0 (gelap)</span>
          <span>128</span>
          <span>255 (terang)</span>
        </div>
        {hoverBin !== null && (
          <div
            className="pointer-events-none absolute top-0 rounded-md border border-slate-200 bg-white px-2 py-1 text-xs text-slate-700"
            style={{ left: `${(x(hoverBin) / WIDTH) * 100}%`, transform: hoverBin > bins / 2 ? 'translateX(-105%)' : 'translateX(5%)' }}
          >
            <p className="tabular-nums text-slate-500">
              Luminance {Math.round(hoverBin * binWidth)}–{Math.round((hoverBin + 1) * binWidth) - 1}
            </p>
            {series.map((item) => (
              <p key={item.label} className="tabular-nums">
                {item.label}: {(item.values[hoverBin] * 100).toFixed(1)}%
              </p>
            ))}
          </div>
        )}
      </div>
    </section>
  )
}
