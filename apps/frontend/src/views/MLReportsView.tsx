'use client'
import { useState, useEffect } from 'react'
import Spinner from '../components/ui/Spinner'
import ErrorBox from '../components/ui/ErrorBox'

// ── Types ─────────────────────────────────────────────────────────────────────

interface PerLabelRow {
  label: string
  precision: number | null
  recall: number | null
  f1: number | null
  support: number | null
}

interface PublishedModel {
  module: string
  registry_key: string
  display_name: string
  hf_repo: string | null
  hf_url: string | null
  task: string
  stage: string
  summary: string
  languages: string[]
  base_model: string
  labels: string[] | string | null
  metrics: Record<string, number>
  metrics_note: string | null
  thresholds: Record<string, number> | null
  published_version: string | null
  published_utc: string | null
  config: string | null
  training_entrypoint: string | null
  detail: { per_label?: PerLabelRow[]; full?: Record<string, unknown> }
}

interface PublishedResponse {
  registry_version: number
  count: number
  labels_are: string
  models: PublishedModel[]
}

// ── Presentation helpers ──────────────────────────────────────────────────────

// Nice labels for the registry's metric keys. Anything unmapped is prettified.
const METRIC_LABELS: Record<string, string> = {
  f1: 'F1',
  precision: 'Precision',
  recall: 'Recall',
  roc_auc: 'ROC-AUC',
  pr_auc: 'PR-AUC',
  macro_f1: 'Macro F1',
  micro_f1: 'Micro F1',
  is_event_f1: 'Is-event F1',
  entity_f1: 'Entity F1',
  token_accuracy: 'Token acc.',
  accuracy: 'Accuracy',
  recall_at_1_domain: 'R@1 (domain)',
  recall_at_1_blended: 'R@1 (blended)',
  mrr: 'MRR',
  bn_f1: 'Bengali F1',
}

// The metric to feature per model (the one the README table leads with).
const HEADLINE_KEY: Record<string, string> = {
  event_detection: 'f1',
  event_classification: 'macro_f1',
  evidence_selection: 'recall_at_1_domain',
  named_entity_recognition: 'entity_f1',
  relation_extraction: 'macro_f1',
}

const STAGE_EMOJI: Record<string, string> = {
  event_detection: '🚦',
  event_classification: '🧭',
  evidence_selection: '🔎',
  named_entity_recognition: '🏷️',
  relation_extraction: '🔗',
}

function prettyKey(k: string): string {
  return METRIC_LABELS[k] ?? k.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase())
}

function pct(v: number): string {
  return `${(v * 100).toFixed(1)}%`
}

function scoreColor(v: number): string {
  return v >= 0.9 ? '#10B981' : v >= 0.75 ? '#F59E0B' : '#EF4444'
}

function langLabel(code: string): string {
  return code === 'bn' ? 'বাংলা' : code === 'en' ? 'English' : code.toUpperCase()
}

// ── Per-label drill-down ──────────────────────────────────────────────────────

function PerLabelTable({ rows }: { rows: PerLabelRow[] }) {
  const sorted = [...rows].sort((a, b) => (b.f1 ?? 0) - (a.f1 ?? 0))
  return (
    <details className="mt-4 group">
      <summary className="cursor-pointer text-[11px] font-semibold uppercase tracking-wide text-gray-400 hover:text-gray-600 select-none">
        Per-label breakdown ({rows.length}) ▾
      </summary>
      <div className="mt-2 rounded-lg overflow-hidden border border-gray-200 overflow-x-auto">
        <table className="w-full text-xs">
          <thead className="bg-gray-100 text-gray-500 font-semibold">
            <tr>
              <th className="px-3 py-2 text-left">Label</th>
              <th className="px-3 py-2 text-right">F1</th>
              <th className="px-3 py-2 text-right">Precision</th>
              <th className="px-3 py-2 text-right">Recall</th>
              <th className="px-3 py-2 text-right">Support</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-100 bg-white">
            {sorted.map(r => (
              <tr key={r.label}>
                <td className="px-3 py-1.5 font-medium text-gray-700">{r.label}</td>
                <td className="px-3 py-1.5 text-right font-semibold" style={{ color: r.f1 != null ? scoreColor(r.f1) : '#9CA3AF' }}>
                  {r.f1 != null ? pct(r.f1) : '—'}
                </td>
                <td className="px-3 py-1.5 text-right text-gray-500">{r.precision != null ? pct(r.precision) : '—'}</td>
                <td className="px-3 py-1.5 text-right text-gray-500">{r.recall != null ? pct(r.recall) : '—'}</td>
                <td className="px-3 py-1.5 text-right text-gray-400">{r.support != null ? r.support.toLocaleString() : '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  )
}

// ── Model card ────────────────────────────────────────────────────────────────

function ModelCard({ m }: { m: PublishedModel }) {
  const headline = HEADLINE_KEY[m.module]
  const entries = Object.entries(m.metrics)
  const hasMetrics = entries.length > 0

  return (
    <div className="rounded-xl border border-gray-100 bg-white shadow-sm overflow-hidden">
      <div className="px-5 pt-5 pb-4">
        <div className="flex items-start justify-between gap-4 flex-wrap">
          <div className="min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <span className="text-lg">{STAGE_EMOJI[m.module] ?? '🤖'}</span>
              <h3 className="text-sm font-bold text-gray-900">{m.display_name}</h3>
              <span className="rounded-full bg-indigo-50 text-indigo-700 px-2 py-0.5 text-[10px] font-semibold">
                {m.stage}
              </span>
            </div>
            <p className="text-[11px] text-gray-500 mt-1 max-w-xl">{m.summary}</p>
            <div className="flex items-center gap-2 mt-1.5 flex-wrap text-[10px] text-gray-400">
              <span className="font-mono">{m.base_model}</span>
              <span>·</span>
              {m.languages.map(l => (
                <span key={l} className="rounded bg-gray-100 px-1.5 py-0.5 text-gray-500">{langLabel(l)}</span>
              ))}
              {m.published_version && (
                <>
                  <span>·</span>
                  <span className="font-mono" title="Published bundle version">{m.published_version.slice(0, 9)}</span>
                </>
              )}
            </div>
          </div>
          {m.hf_url && (
            <a
              href={m.hf_url}
              target="_blank"
              rel="noopener noreferrer"
              className="shrink-0 rounded-lg border border-gray-200 bg-white px-3 py-1.5 text-xs font-semibold text-gray-700 hover:bg-gray-50 hover:border-gray-300 transition-colors"
            >
              🤗 Hugging Face ↗
            </a>
          )}
        </div>

        {/* Metrics */}
        {hasMetrics ? (
          <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
            {entries.map(([k, v]) => {
              const featured = k === headline
              return (
                <div
                  key={k}
                  className={`rounded-lg border p-3 text-center ${featured ? 'border-indigo-200 bg-indigo-50/50' : 'border-gray-100 bg-gray-50'}`}
                >
                  <p className="text-[10px] text-gray-500 font-medium">{prettyKey(k)}</p>
                  <p className={featured ? 'font-bold text-base' : 'font-semibold text-sm'} style={{ color: scoreColor(v) }}>
                    {pct(v)}
                  </p>
                </div>
              )
            })}
          </div>
        ) : (
          <div className="mt-4 rounded-lg border border-dashed border-gray-200 bg-gray-50 px-3 py-4 text-center text-xs text-gray-400">
            Metrics not yet recorded for this model.
          </div>
        )}

        {m.metrics_note && (
          <p className="mt-2 text-[11px] text-gray-500 italic">{m.metrics_note}</p>
        )}

        {m.thresholds && (
          <p className="mt-2 text-[11px] text-gray-400">
            Decision thresholds:{' '}
            {Object.entries(m.thresholds).map(([k, v], i) => (
              <span key={k} className="font-mono">
                {i > 0 ? ' · ' : ''}{k} {typeof v === 'number' ? v : String(v)}
              </span>
            ))}
          </p>
        )}

        {m.detail?.per_label && m.detail.per_label.length > 0 && (
          <PerLabelTable rows={m.detail.per_label} />
        )}
      </div>
    </div>
  )
}

// ── Main view ─────────────────────────────────────────────────────────────────

export default function MLReportsView() {
  const [data, setData]     = useState<PublishedResponse | null>(null)
  const [loading, setLoad]  = useState(true)
  const [error, setError]   = useState<string | null>(null)

  useEffect(() => {
    fetch('/api/ml/published')
      .then(r => { if (!r.ok) throw new Error(`${r.status}`); return r.json() })
      .then(setData)
      .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => setLoad(false))
  }, [])

  if (loading) return <Spinner />
  if (error)   return <ErrorBox message={error} />

  const models = data?.models ?? []

  return (
    <div className="space-y-6 max-w-5xl">
      {/* Header */}
      <div>
        <h1 className="text-xl font-bold text-gray-900">Model Evaluation</h1>
        <p className="text-sm text-gray-500 mt-0.5">
          Test-set metrics for the five published NewsIntel models, in pipeline order.
        </p>
      </div>

      {/* Silver-label provenance banner — these are not gold-standard numbers */}
      <div className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-800">
        <strong>Silver-label metrics.</strong> Evaluated against labels generated by an
        LLM teacher, not human ground truth — read them as <em>agreement with the teacher</em>.
        The evidence selector&rsquo;s blended R@1 is lifted by public benchmarks, so its
        domain figure is shown. Per-stage strength does not imply pipeline strength:
        end-to-end field exact-match is far lower. See{' '}
        <code className="bg-amber-100 px-1 rounded">docs/models/evaluation-status.md</code>.
      </div>

      {/* Cards */}
      {models.length === 0 ? (
        <div className="rounded-xl border border-dashed border-gray-200 p-12 text-center text-sm text-gray-400">
          No models found in the registry.
          <p className="mt-1 text-xs">
            Expected <code className="bg-gray-100 px-1 rounded">model_registry.yaml</code> at the repository root.
          </p>
        </div>
      ) : (
        <>
          <div className="space-y-6">
            {models.map(m => <ModelCard key={m.module} m={m} />)}
          </div>
          <p className="text-[11px] text-gray-400 pt-2">
            {models.length} published models · registry v{data?.registry_version} · all{' '}
            <code className="mx-1 bg-gray-100 px-1 rounded">xlm-roberta-base</code> fine-tunes,
            served as INT8 ONNX.
          </p>
        </>
      )}
    </div>
  )
}
