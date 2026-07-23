'use client'
import { useState, useEffect } from 'react'
import Spinner from '../components/ui/Spinner'
import ErrorBox from '../components/ui/ErrorBox'

// ── Types ─────────────────────────────────────────────────────────────────────

interface BinaryReport {
  filename: string
  model_name: string
  version: string
  split: string
  n_samples: number
  threshold: number
  accuracy: number
  f1_event: number
  precision_event: number
  recall_event: number
  f1_no_event: number
  macro_f1: number
  weighted_f1: number
  true_positives: number
  false_positives: number
  false_negatives: number
  true_negatives: number
  roc_auc?: number
  evaluated_at: string
}

interface MulticlassReport {
  filename: string
  model_name: string
  version: string
  split: string
  classes: string[]
  n_samples: number
  accuracy: number
  macro_f1: number
  weighted_f1: number
  per_class: Record<string, { f1: number; precision: number; recall: number; support: number }>
  evaluated_at: string
}

type Report = (BinaryReport | MulticlassReport) & { filename: string }

// ── Helpers ───────────────────────────────────────────────────────────────────

function fmt(iso: string | null | undefined) {
  if (!iso) return '—'
  return new Date(iso).toLocaleString('en-GB', {
    day: '2-digit', month: 'short', year: 'numeric',
    hour: '2-digit', minute: '2-digit',
  })
}

function Pct({ v, bold }: { v: number; bold?: boolean }) {
  const color = v >= 0.9 ? '#10B981' : v >= 0.75 ? '#F59E0B' : '#EF4444'
  return (
    <span className={bold ? 'font-bold text-sm' : 'font-semibold text-xs'} style={{ color }}>
      {(v * 100).toFixed(1)}%
    </span>
  )
}

function isBinary(r: Report): r is BinaryReport & { filename: string } {
  return 'f1_event' in r
}

// ── Binary report card ────────────────────────────────────────────────────────

function BinaryReportCard({ r }: { r: BinaryReport & { filename: string } }) {
  const total = r.true_positives + r.false_positives + r.false_negatives + r.true_negatives
  const fp_rate = total > 0 ? ((r.false_positives / total) * 100).toFixed(1) : '0'
  const fn_rate = total > 0 ? ((r.false_negatives / total) * 100).toFixed(1) : '0'

  return (
    <div className="rounded-xl border border-gray-100 bg-white shadow-sm overflow-hidden">
      <div className="px-5 pt-5 pb-4">
        <div className="flex items-start justify-between gap-4 flex-wrap">
          <div>
            <div className="flex items-center gap-2">
              <span className="text-lg">⚡</span>
              <h3 className="text-sm font-bold text-gray-900">{r.model_name}</h3>
              <span className="rounded-full bg-blue-50 text-blue-700 px-2 py-0.5 text-[10px] font-semibold">
                Binary Relevance
              </span>
            </div>
            <p className="text-xs text-gray-400 mt-0.5 font-mono">{r.version}</p>
            <p className="text-[11px] text-gray-400 mt-0.5">
              Evaluated on {r.n_samples.toLocaleString()} test samples · {fmt(r.evaluated_at)}
            </p>
          </div>
          <div className="text-right">
            <p className="text-xs text-gray-400">Test Accuracy</p>
            <Pct v={r.accuracy} bold />
          </div>
        </div>

        {/* Metric bar */}
        <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
          {[
            { label: 'F1 (event)',   v: r.f1_event        },
            { label: 'Precision',    v: r.precision_event  },
            { label: 'Recall',       v: r.recall_event     },
            { label: 'Macro F1',     v: r.macro_f1         },
          ].map(({ label, v }) => (
            <div key={label} className="rounded-lg border border-gray-100 bg-gray-50 p-3 text-center">
              <p className="text-[10px] text-gray-500 font-medium">{label}</p>
              <Pct v={v} bold />
            </div>
          ))}
        </div>
      </div>

      {/* Confusion matrix summary */}
      <div className="border-t border-gray-100 bg-gray-50 px-5 py-4">
        <p className="text-[10px] font-semibold uppercase tracking-wide text-gray-400 mb-3">
          Confusion matrix
        </p>
        <div className="grid grid-cols-2 gap-2 max-w-xs">
          {[
            { label: 'True Positives',  value: r.true_positives,  color: '#D1FAE5', text: '#065F46' },
            { label: 'False Positives', value: r.false_positives, color: '#FEE2E2', text: '#991B1B', note: `${fp_rate}%` },
            { label: 'False Negatives', value: r.false_negatives, color: '#FEF3C7', text: '#92400E', note: `${fn_rate}%` },
            { label: 'True Negatives',  value: r.true_negatives,  color: '#EDE9FE', text: '#5B21B6' },
          ].map(({ label, value, color, text, note }) => (
            <div key={label} className="rounded-lg p-3 text-center" style={{ background: color }}>
              <p className="text-[10px] font-medium" style={{ color: text }}>{label}</p>
              <p className="text-xl font-bold" style={{ color: text }}>{value.toLocaleString()}</p>
              {note && <p className="text-[10px]" style={{ color: text }}>{note} of total</p>}
            </div>
          ))}
        </div>
        {r.roc_auc !== undefined && (
          <p className="mt-2 text-xs text-gray-400">
            ROC AUC: <span className="font-semibold text-gray-700">{(r.roc_auc * 100).toFixed(1)}%</span>
          </p>
        )}
      </div>

      {/* Image */}
      <ConfusionMatrixImg modelName={r.model_name} version={r.version} />
    </div>
  )
}

// ── Multiclass report card ────────────────────────────────────────────────────

function MulticlassReportCard({ r }: { r: MulticlassReport & { filename: string } }) {
  return (
    <div className="rounded-xl border border-gray-100 bg-white shadow-sm overflow-hidden">
      <div className="px-5 pt-5 pb-4">
        <div className="flex items-start justify-between gap-4 flex-wrap">
          <div>
            <div className="flex items-center gap-2">
              <span className="text-lg">🏷️</span>
              <h3 className="text-sm font-bold text-gray-900">{r.model_name}</h3>
              <span className="rounded-full bg-purple-50 text-purple-700 px-2 py-0.5 text-[10px] font-semibold">
                Event Type
              </span>
            </div>
            <p className="text-xs text-gray-400 mt-0.5 font-mono">{r.version}</p>
            <p className="text-[11px] text-gray-400 mt-0.5">
              {r.classes?.join(' · ')} · {r.n_samples.toLocaleString()} test samples · {fmt(r.evaluated_at)}
            </p>
          </div>
          <div className="text-right">
            <p className="text-xs text-gray-400">Test Accuracy</p>
            <Pct v={r.accuracy} bold />
          </div>
        </div>

        <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3">
          {[
            { label: 'Macro F1',    v: r.macro_f1    },
            { label: 'Weighted F1', v: r.weighted_f1 },
            { label: 'Accuracy',    v: r.accuracy    },
          ].map(({ label, v }) => (
            <div key={label} className="rounded-lg border border-gray-100 bg-gray-50 p-3 text-center">
              <p className="text-[10px] text-gray-500 font-medium">{label}</p>
              <Pct v={v} bold />
            </div>
          ))}
        </div>
      </div>

      {/* Per-class table */}
      {r.per_class && (
        <div className="border-t border-gray-100 bg-gray-50 px-5 py-4">
          <p className="text-[10px] font-semibold uppercase tracking-wide text-gray-400 mb-2">
            Per-class performance
          </p>
          <div className="rounded-lg overflow-hidden border border-gray-200">
            <table className="w-full text-xs">
              <thead className="bg-gray-100 text-gray-500 font-semibold">
                <tr>
                  <th className="px-3 py-2 text-left">Class</th>
                  <th className="px-3 py-2 text-right">F1</th>
                  <th className="px-3 py-2 text-right">Precision</th>
                  <th className="px-3 py-2 text-right">Recall</th>
                  <th className="px-3 py-2 text-right">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-100 bg-white">
                {Object.entries(r.per_class)
                  .sort(([, a], [, b]) => b.f1 - a.f1)
                  .map(([cls, s]) => (
                    <tr key={cls}>
                      <td className="px-3 py-2 font-medium text-gray-700 capitalize">{cls}</td>
                      <td className="px-3 py-2 text-right">
                        <Pct v={s.f1} />
                      </td>
                      <td className="px-3 py-2 text-right text-gray-500">{(s.precision * 100).toFixed(1)}%</td>
                      <td className="px-3 py-2 text-right text-gray-500">{(s.recall * 100).toFixed(1)}%</td>
                      <td className="px-3 py-2 text-right text-gray-400">{s.support}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>

          {/* Crop report imbalance warning */}
          {r.per_class['crop_report'] && r.per_class['crop_report'].support < 15 && (
            <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-700">
              ⚠️ <strong>crop_report</strong> has only {r.per_class['crop_report'].support} test samples.
              F1={`${(r.per_class['crop_report'].f1 * 100).toFixed(0)}%`} is unreliable at this scale — collect more labeled data.
            </div>
          )}
        </div>
      )}

      {/* Image */}
      <ConfusionMatrixImg modelName={r.model_name} version={r.version} />
    </div>
  )
}

// ── Shared confusion matrix image ─────────────────────────────────────────────

function ConfusionMatrixImg({ modelName, version }: { modelName: string; version: string }) {
  const filename = `${modelName}_${version}.png`
  const [ok, setOk]     = useState(true)
  const [loaded, setLoaded] = useState(false)

  if (!ok) return null
  return (
    <div className="border-t border-gray-100 px-5 py-4">
      <p className="text-[10px] font-semibold uppercase tracking-wide text-gray-400 mb-2">
        Confusion matrix image
      </p>
      <img
        src={`/api/ml/images/${filename}`}
        alt={`Confusion matrix ${modelName} ${version}`}
        className={`rounded-lg border border-gray-200 max-w-sm transition-opacity ${loaded ? 'opacity-100' : 'opacity-0'}`}
        onLoad={() => setLoaded(true)}
        onError={() => setOk(false)}
      />
    </div>
  )
}

// ── Main view ─────────────────────────────────────────────────────────────────

export default function MLReportsView() {
  const [reports, setReports] = useState<Report[]>([])
  const [loading, setLoading] = useState(true)
  const [error,   setError]   = useState<string | null>(null)
  const [filter,  setFilter]  = useState<'all' | 'binary_relevance' | 'event_type'>('all')

  useEffect(() => {
    fetch('/api/ml/reports')
      .then(r => { if (!r.ok) throw new Error(`${r.status}`); return r.json() })
      .then(setReports)
      .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => setLoading(false))
  }, [])

  if (loading) return <Spinner />
  if (error)   return <ErrorBox message={error} />

  const displayed = reports.filter(r =>
    filter === 'all'
      ? true
      : filter === 'binary_relevance'
        ? isBinary(r)
        : !isBinary(r)
  )

  return (
    <div className="space-y-6 max-w-5xl">
      {/* Header */}
      <div>
        <h1 className="text-xl font-bold text-gray-900">Evaluation Reports</h1>
        <p className="text-sm text-gray-500 mt-0.5">
          Held-out test set metrics for all trained model versions
        </p>
      </div>

      {/* Filter + count */}
      <div className="flex items-center gap-2 flex-wrap">
        {[
          { value: 'all',              label: 'All models'    },
          { value: 'binary_relevance', label: 'Binary Relevance' },
          { value: 'event_type',       label: 'Event Type'   },
        ].map(({ value, label }) => (
          <button
            key={value}
            onClick={() => setFilter(value as typeof filter)}
            className={`rounded-full px-3 py-1 text-xs font-semibold transition-all border ${
              filter === value
                ? 'border-transparent text-white bg-blue-600 shadow'
                : 'border-gray-200 text-gray-600 bg-white hover:bg-gray-50'
            }`}
          >
            {label}
          </button>
        ))}
        <span className="ml-auto text-xs text-gray-400 self-center">
          {displayed.length} report{displayed.length !== 1 ? 's' : ''}
        </span>
      </div>

      {/* Report cards */}
      {displayed.length === 0 ? (
        <div className="rounded-xl border border-dashed border-gray-200 p-12 text-center text-sm text-gray-400">
          No evaluation reports found.
          <p className="mt-1 text-xs">Run <code className="bg-gray-100 px-1 rounded">python ml/legacy_sklearn/scripts/train_all.py</code> to generate reports.</p>
        </div>
      ) : (
        <div className="space-y-6">
          {displayed.map(r =>
            isBinary(r)
              ? <BinaryReportCard   key={r.filename} r={r} />
              : <MulticlassReportCard key={r.filename} r={r as MulticlassReport & { filename: string }} />
          )}
        </div>
      )}
    </div>
  )
}
