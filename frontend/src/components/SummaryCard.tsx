import type { MetricSummary, Summary } from '../api'

interface Props {
  summary: Summary | null
}

const formatMetric = (metric: MetricSummary) =>
  metric.map50_std === null ? metric.map50_mean.toFixed(3) : `${metric.map50_mean.toFixed(3)} ± ${metric.map50_std.toFixed(3)}`

function Figure({ title, metric }: { title: string; metric: MetricSummary }) {
  return (
    <div>
      <p className="text-sm text-slate-500">{title}</p>
      <p className="mt-1 text-3xl font-semibold tabular-nums text-slate-900">{formatMetric(metric)}</p>
      <p className="mt-1 text-xs text-slate-500">
        {metric.experiment}, {metric.n_seeds} seed
      </p>
    </div>
  )
}

export default function SummaryCard({ summary }: Props) {
  return (
    <section aria-labelledby="summary-title" className="rounded-lg border border-slate-200 bg-white p-6">
      <h2 id="summary-title" className="text-sm font-semibold text-slate-900">
        Hasil riset: mAP@0.5 di test set malam
      </h2>
      {summary?.available && summary.baseline && summary.clahe && summary.map50_difference !== null ? (
        <div className="mt-4 grid gap-6 sm:grid-cols-3">
          <Figure title="Tanpa CLAHE (baseline)" metric={summary.baseline} />
          <Figure title="Dengan CLAHE" metric={summary.clahe} />
          <div>
            <p className="text-sm text-slate-500">Selisih</p>
            <p className="mt-1 text-3xl font-semibold tabular-nums text-accent">
              {summary.map50_difference >= 0 ? '+' : '−'}
              {Math.abs(summary.map50_difference).toFixed(3)}
            </p>
            <p className="mt-1 text-xs text-slate-500">CLAHE dikurangi baseline</p>
          </div>
        </div>
      ) : (
        <p className="mt-3 text-sm text-slate-500">
          Angka belum tersedia. Ringkasan muncul setelah eksperimen selesai dan results/summary.csv dibuat.
        </p>
      )}
    </section>
  )
}
