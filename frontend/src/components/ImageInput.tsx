import { useState, type DragEvent } from 'react'
import { assetUrl, type Example } from '../api'

interface Props {
  examples: Example[]
  fileName: string | null
  activeExample: string | null
  maxUploadMb: number
  disabled: boolean
  onFile: (file: File) => void
  onExample: (example: Example) => void
}

const ACCEPTED = 'image/jpeg,image/png,image/webp'

export default function ImageInput({ examples, fileName, activeExample, maxUploadMb, disabled, onFile, onExample }: Props) {
  const [dragging, setDragging] = useState(false)

  const onDrop = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault()
    setDragging(false)
    const dropped = event.dataTransfer.files[0]
    if (dropped && !disabled) onFile(dropped)
  }

  return (
    <section aria-label="Input foto" className="space-y-4">
      <label
        onDragOver={(event) => {
          event.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={`flex h-36 cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed px-4 text-center text-sm transition-colors has-[:focus-visible]:border-accent ${
          dragging ? 'border-accent bg-accent-soft' : 'border-slate-300 bg-white hover:border-slate-400'
        } ${disabled ? 'pointer-events-none opacity-60' : ''}`}
      >
        <span className="font-semibold text-slate-900">Tarik foto jalan ke sini</span>
        <span className="mt-1 text-slate-500">atau klik untuk memilih file (JPG, PNG, WEBP, maks {maxUploadMb} MB)</span>
        {fileName && <span className="mt-2 max-w-full truncate text-xs text-slate-600">{fileName}</span>}
        <input
          type="file"
          accept={ACCEPTED}
          disabled={disabled}
          className="sr-only"
          onChange={(event) => {
            const chosen = event.target.files?.[0]
            if (chosen) onFile(chosen)
            event.target.value = ''
          }}
        />
      </label>

      {examples.length > 0 && (
        <div>
          <p className="mb-2 text-sm text-slate-500">Atau coba contoh citra test malam:</p>
          <ul className="grid grid-cols-3 gap-2 sm:grid-cols-6">
            {examples.map((example, index) => {
              const active = example.name === activeExample
              return (
                <li key={example.name}>
                  <button
                    type="button"
                    disabled={disabled}
                    onClick={() => onExample(example)}
                    aria-pressed={active}
                    className={`block w-full overflow-hidden rounded-lg border-2 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:opacity-60 ${
                      active ? 'border-accent' : 'border-transparent hover:border-slate-300'
                    }`}
                  >
                    <img
                      src={assetUrl(example.url)}
                      alt={`Contoh citra jalan malam ${index + 1}`}
                      className="aspect-square w-full bg-slate-200 object-cover"
                      loading="lazy"
                    />
                  </button>
                </li>
              )
            })}
          </ul>
        </div>
      )}
    </section>
  )
}
