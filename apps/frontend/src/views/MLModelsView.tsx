'use client'
import { useState, useEffect } from 'react'
import Spinner from '../components/ui/Spinner'
import ErrorBox from '../components/ui/ErrorBox'

// ── Types ─────────────────────────────────────────────────────────────────────

interface ModelEntry {
  name: string
  version: string
  task: string
  status: 'production' | 'staging' | 'archived'
  model_type: string
  artifact_path: string
  training_dataset_version: string | null
  metrics: Record<string, number | string | object>
  quality_passed: boolean
  registered_at: string
  promoted_at: string | null
}

interface MLSummary {
  total_versions: number
  production_count: number
  staging_count: number
  archived_count: number
  production_models: Array<{
    name: string
    version: string
    task: string
    model_type: string
    registered_at: string
    promoted_at: string | null
    key_metrics: Record<string, number>
  }>
}

// ── Constants ─────────────────────────────────────────────────────────────────

const STATUS_STYLE: Record<string, { bg: string; text: string; label: string }> = {
  production: { bg: '#D1FAE5', text: '#065F46', label: 'Production' },
  staging:    { bg: '#FEF3C7', text: '#92400E', label: 'Staging'    },
  archived:   { bg: '#F3F4F6', text: '#6B7280', label: 'Archived'   },
}

const TASK_STYLE: Record<string, { icon: string; label: string; color: string }> = {
  binary_relevance: { icon: '⚡', label: 'Binary Relevance', color: '#3B82F6' },
  event_type:       { icon: '🏷️', label: 'Event Type',       color: '#8B5CF6' },
}

const METRIC_DISPLAY: Record<string, string> = {
  val_f1_event:       'F1 (event)',
  val_recall_event:   'Recall',
  val_precision_event:'Precision',
  val_macro_f1:       'Macro F1',
  val_accuracy:       'Accuracy',
  cv_f1_mean:         'CV F1',
  cv_macro_f1_mean:   'CV F1',
  accuracy:           'Test Accuracy',
  macro_f1:           'Test Macro F1',
  f1_event:           'Test F1',
}

// ── Helpers ───────────────────────────────────────────────────────────────────

function fmt(iso: string | null | undefined) {
  if (!iso) return '—'
  return new Date(iso).toLocaleString('en-GB', {
    day: '2-digit', month: 'short', year: 'numeric',
    hour: '2-digit', minute: '2-digit',
  })
}

function fmtPct(v: unknown) {
  if (typeof v !== 'number') return '—'
  return `${(v * 100).toFixed(1)}%`
}

// ── Sub-components ────────────────────────────────────────────────────────────

function StatusBadge({ status }: { status: string }) {
  const s = STATUS_STYLE[status] ?? { bg: '#F3F4F6', text: '#6B7280', label: status }
  return (
    <span
      className="inline-block rounded-full px-2.5 py-0.5 text-[11px] font-bold"
      style={{ background: s.bg, color: s.text }}
    >
      {s.label}
    </span>
  )
}

function MetricPill({ label, value }: { label: string; value: number }) {
  const pct   = value * 100
  const color = pct >= 90 ? '#10B981' : pct >= 75 ? '#F59E0B' : '#EF4444'
  return (
    <div className="flex flex-col items-center rounded-lg border border-gray-100 bg-gray-50 px-3 py-2 min-w-[80px]">
      <span className="text-[10px] text-gray-500 font-medium mb-0.5">{label}</span>
      <span className="text-sm font-bold" style={{ color }}>{pct.toFixed(1)}%</span>
    </div>
  )
}

function SummaryCard({ label, value, color }: { label: string; value: number; color: string }) {
  return (
    <div className="rounded-xl border border-gray-100 bg-white p-5 shadow-sm">
      <p className="text-xs font-medium text-gray-500 mb-1">{label}</p>
      <p className="text-3xl font-bold" style={{ color }}>{value}</p>
    </div>
  )
}

function ModelCard({ model }: { model: ModelEntry }) {
  const [open, setOpen] = useState(false)
  const task   = TASK_STYLE[model.task] ?? { icon: '🤖', label: model.task, color: '#6B7280' }
  const metrics = model.metrics as Record<string, number>

  const keyMetrics = Object.entries(METRIC_DISPLAY)
    .map(([k, label]) => ({ label, value: metrics[k] }))
    .filter(({ value }) => typeof value === 'number' && value > 0)
    .slice(0, 4)

  // Per-class metrics if available
  const perClass = (model.metrics as any).per_class as
    Record<string, { f1: number; precision: number; recall: number; support: number }> | undefined

  return (
    <div className={`rounded-xl border bg-white shadow-sm overflow-hidden transition-all ${
      model.status === 'production' ? 'border-green-200' : 'border-gray-100'
    }`}>
      {/* Header */}
      <div className="flex items-start gap-4 p-5">
        <div
          className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl text-xl"
          style={{ background: task.color + '18' }}
        >
          {task.icon}
        </div>

        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <h3 className="text-sm font-bold text-gray-900">{model.name}</h3>
            <StatusBadge status={model.status} />
            {model.quality_passed && (
              <span className="text-[10px] font-semibold text-green-600 bg-green-50 rounded-full px-2 py-0.5">
                ✓ QA passed
              </span>
            )}
          </div>
          <div className="mt-0.5 flex items-center gap-3 flex-wrap">
            <span className="text-xs text-gray-400 font-mono">{model.version}</span>
            <span className="text-xs text-gray-400">
              {task.label} · {model.model_type.replace(/_/g, ' ')}
            </span>
          </div>
          <div className="mt-0.5 text-[11px] text-gray-400">
            Registered {fmt(model.registered_at)}
            {model.promoted_at && <span> · Promoted {fmt(model.promoted_at)}</span>}
          </div>
        </div>

        <button
          onClick={() => setOpen(o => !o)}
          className="shrink-0 rounded-lg border border-gray-200 px-3 py-1.5 text-xs font-medium text-gray-500 hover:bg-gray-50 transition-colors"
        >
          {open ? '▲ Less' : '▼ Details'}
        </button>
      </div>

      {/* Key metrics row */}
      {keyMetrics.length > 0 && (
        <div className="px-5 pb-4 flex gap-2 flex-wrap">
          {keyMetrics.map(({ label, value }) => (
            <MetricPill key={label} label={label} value={value as number} />
          ))}
        </div>
      )}

      {/* Expanded details */}
      {open && (
        <div className="border-t border-gray-100 bg-gray-50 px-5 py-4 space-y-4">
          {/* Confusion matrix image */}
          <ConfusionMatrixImage modelName={model.name} version={model.version} />

          {/* Per-class breakdown */}
          {perClass && Object.keys(perClass).length > 0 && (
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-wide text-gray-400 mb-2">
                Per-class performance (val set)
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
                    {Object.entries(perClass).map(([cls, s]) => (
                      <tr key={cls}>
                        <td className="px-3 py-2 font-medium text-gray-700 capitalize">{cls}</td>
                        <td className="px-3 py-2 text-right font-semibold" style={{
                          color: s.f1 >= 0.9 ? '#10B981' : s.f1 >= 0.75 ? '#F59E0B' : '#EF4444'
                        }}>{fmtPct(s.f1)}</td>
                        <td className="px-3 py-2 text-right text-gray-600">{fmtPct(s.precision)}</td>
                        <td className="px-3 py-2 text-right text-gray-600">{fmtPct(s.recall)}</td>
                        <td className="px-3 py-2 text-right text-gray-400">{s.support}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Raw metrics */}
          <details className="text-xs">
            <summary className="cursor-pointer text-gray-400 hover:text-gray-600 font-medium">
              All metrics (raw)
            </summary>
            <pre className="mt-2 rounded-lg bg-gray-900 text-green-400 p-3 overflow-x-auto text-[10px] leading-relaxed">
              {JSON.stringify(
                Object.fromEntries(
                  Object.entries(metrics).filter(([, v]) => typeof v !== 'object')
                ),
                null, 2
              )}
            </pre>
          </details>
        </div>
      )}
    </div>
  )
}

function ConfusionMatrixImage({ modelName, version }: { modelName: string; version: string }) {
  const filename = `${modelName}_${version}.png`
  const src      = `/api/ml/images/${filename}`
  const [ok, setOk]   = useState(true)
  const [loaded, setLoaded] = useState(false)

  if (!ok) return null
  return (
    <div>
      <p className="text-[10px] font-semibold uppercase tracking-wide text-gray-400 mb-2">
        Confusion matrix
      </p>
      <img
        src={src}
        alt={`Confusion matrix for ${modelName} ${version}`}
        className={`rounded-lg border border-gray-200 max-w-xs transition-opacity ${loaded ? 'opacity-100' : 'opacity-0'}`}
        onLoad={() => setLoaded(true)}
        onError={() => setOk(false)}
      />
    </div>
  )
}

// ── Main view ─────────────────────────────────────────────────────────────────

export default function MLModelsView() {
  const [models,  setModels]  = useState<ModelEntry[]>([])
  const [summary, setSummary] = useState<MLSummary | null>(null)
  const [loading, setLoading] = useState(true)
  const [error,   setError]   = useState<string | null>(null)
  const [filter,  setFilter]  = useState<'all' | 'production' | 'staging' | 'archived'>('all')

  useEffect(() => {
    Promise.all([
      fetch('/api/ml/models').then(r => { if (!r.ok) throw new Error(`${r.status}`); return r.json() }),
      fetch('/api/ml/summary').then(r => { if (!r.ok) throw new Error(`${r.status}`); return r.json() }),
    ])
      .then(([m, s]) => { setModels(m); setSummary(s) })
      .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => setLoading(false))
  }, [])

  if (loading) return <Spinner />
  if (error)   return <ErrorBox message={error} />

  const displayed = filter === 'all' ? models : models.filter(m => m.status === filter)

  return (
    <div className="space-y-6 max-w-5xl">
      {/* Header */}
      <div>
        <h1 className="text-xl font-bold text-gray-900">Model Registry</h1>
        <p className="text-sm text-gray-500 mt-0.5">
          Trained classifiers tracked by the NewsIntel ML platform
        </p>
      </div>

      {/* Summary cards */}
      {summary && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <SummaryCard label="Total versions"   value={summary.total_versions}   color="#374151" />
          <SummaryCard label="In production"    value={summary.production_count} color="#10B981" />
          <SummaryCard label="Staging"          value={summary.staging_count}    color="#F59E0B" />
          <SummaryCard label="Archived"         value={summary.archived_count}   color="#9CA3AF" />
        </div>
      )}

      {/* Filter pills */}
      <div className="flex gap-2 flex-wrap">
        {(['all', 'production', 'staging', 'archived'] as const).map(f => (
          <button
            key={f}
            onClick={() => setFilter(f)}
            className={`rounded-full px-3 py-1 text-xs font-semibold transition-all border ${
              filter === f
                ? 'border-transparent text-white bg-blue-600 shadow'
                : 'border-gray-200 text-gray-600 bg-white hover:bg-gray-50'
            }`}
          >
            {f.charAt(0).toUpperCase() + f.slice(1)}
          </button>
        ))}
        <span className="ml-auto text-xs text-gray-400 self-center">
          {displayed.length} version{displayed.length !== 1 ? 's' : ''}
        </span>
      </div>

      {/* Model cards */}
      {displayed.length === 0 ? (
        <div className="rounded-xl border border-dashed border-gray-200 p-12 text-center text-sm text-gray-400">
          No models found.
          <p className="mt-1 text-xs">Run <code className="bg-gray-100 px-1 rounded">python ml/legacy_sklearn/scripts/train_all.py</code> to train your first model.</p>
        </div>
      ) : (
        <div className="space-y-4">
          {displayed.map(m => (
            <ModelCard key={`${m.name}-${m.version}`} model={m} />
          ))}
        </div>
      )}
    </div>
  )
}
