import { useEffect, useRef, useState } from 'react'
import type { Limits, Mode, ModelKey } from '../api'
import Segmented from './Segmented'
import Slider from './Slider'
import Switch from './Switch'

export interface Controls {
  mode: Mode
  model: ModelKey
  useClahe: boolean
  conf: number
  clipLimit: number
  tile: number
}

interface Props {
  controls: Controls
  limits: Limits
  tunedClahe: { clipLimit: number; tile: number }
  onChange: (patch: Partial<Controls>) => void
}

const MODE_OPTIONS: { value: Mode; label: string }[] = [
  { value: 'compare', label: 'Bandingkan' },
  { value: 'single', label: 'Satu model' },
]
const MODEL_OPTIONS: { value: ModelKey; label: string }[] = [
  { value: 'e1', label: 'Model baseline' },
  { value: 'e3', label: 'Model CLAHE' },
]

function ClahePopover({ controls, limits, tunedClahe, onChange }: Props) {
  const [open, setOpen] = useState(false)
  const container = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    const closeOnOutside = (event: MouseEvent) => {
      if (!container.current?.contains(event.target as Node)) setOpen(false)
    }
    const closeOnEscape = (event: KeyboardEvent) => event.key === 'Escape' && setOpen(false)
    document.addEventListener('mousedown', closeOnOutside)
    document.addEventListener('keydown', closeOnEscape)
    return () => {
      document.removeEventListener('mousedown', closeOnOutside)
      document.removeEventListener('keydown', closeOnEscape)
    }
  }, [open])

  return (
    <div ref={container} className="relative">
      <button
        type="button"
        aria-expanded={open}
        aria-controls="clahe-settings"
        onClick={() => setOpen((value) => !value)}
        className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-700 hover:bg-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
      >
        Pengaturan CLAHE
        <span className="ml-2 tabular-nums text-slate-500">
          {controls.clipLimit.toFixed(1)} · {controls.tile}×{controls.tile}
        </span>
      </button>
      {open && (
        <div
          id="clahe-settings"
          role="dialog"
          aria-label="Pengaturan CLAHE"
          className="absolute right-0 z-10 mt-2 w-72 space-y-4 rounded-lg border border-slate-200 bg-white p-4 shadow-sm max-md:left-0 max-md:right-auto"
        >
          <Slider
            label="clipLimit"
            value={controls.clipLimit}
            min={limits.clip_limit_range[0]}
            max={limits.clip_limit_range[1]}
            step={0.1}
            format={(value) => value.toFixed(1)}
            onChange={(clipLimit) => onChange({ clipLimit })}
          />
          <div className="space-y-1 text-sm text-slate-600">
            <p>Ukuran tile</p>
            <Segmented
              label="Ukuran tile"
              options={limits.tiles.map((tile) => ({ value: tile, label: `${tile}×${tile}` }))}
              value={controls.tile}
              onChange={(tile) => onChange({ tile })}
            />
          </div>
          <button
            type="button"
            onClick={() => onChange(tunedClahe)}
            className="text-sm text-accent hover:underline focus-visible:outline-2 focus-visible:outline-accent"
          >
            Kembalikan ke nilai hasil tuning
          </button>
        </div>
      )}
    </div>
  )
}

export default function ControlBar(props: Props) {
  const { controls, limits, onChange } = props
  return (
    <section aria-label="Pengaturan deteksi" className="flex flex-wrap items-end gap-x-6 gap-y-4 rounded-lg border border-slate-200 bg-white p-4">
      <Segmented label="Mode" options={MODE_OPTIONS} value={controls.mode} onChange={(mode) => onChange({ mode })} />
      {controls.mode === 'single' && (
        <>
          <Segmented label="Model" options={MODEL_OPTIONS} value={controls.model} onChange={(model) => onChange({ model })} />
          <Switch label="CLAHE" checked={controls.useClahe} onChange={(useClahe) => onChange({ useClahe })} />
        </>
      )}
      <div className="w-full sm:w-56">
        <Slider
          label="Confidence minimum"
          value={controls.conf}
          min={limits.conf_range[0]}
          max={limits.conf_range[1]}
          step={0.05}
          format={(value) => value.toFixed(2)}
          onChange={(conf) => onChange({ conf })}
        />
      </div>
      <div className="md:ml-auto">
        <ClahePopover {...props} />
      </div>
    </section>
  )
}
