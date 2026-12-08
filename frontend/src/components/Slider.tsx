interface Props {
  label: string
  value: number
  min: number
  max: number
  step: number
  format?: (value: number) => string
  onChange: (value: number) => void
}

export default function Slider({ label, value, min, max, step, format = String, onChange }: Props) {
  return (
    <label className="block min-w-44 text-sm">
      <span className="flex justify-between text-slate-600">
        {label}
        <span className="font-semibold tabular-nums text-slate-900">{format(value)}</span>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        className="mt-1 w-full accent-accent"
      />
    </label>
  )
}
