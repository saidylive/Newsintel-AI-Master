'use client'
import { useState, useEffect } from 'react'
import Spinner from '../components/ui/Spinner'
import ErrorBox from '../components/ui/ErrorBox'

// ── Types (mirror /ml/published) ──────────────────────────────────────────────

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
  detail: { per_label?: unknown[]; full?: Record<string, unknown> }
}

interface PublishedResponse {
  registry_version: number
  count: number
  labels_are: string
  models: PublishedModel[]
}

// ── Presentation helpers (shared shape with MLReportsView) ────────────────────

const STAGE_EMOJI: Record<string, string> = {
  event_detection: '🚦',
  event_classification: '🧭',
  evidence_selection: '🔎',
  named_entity_recognition: '🏷️',
  relation_extraction: '🔗',
}

const METRIC_LABELS: Record<string, string> = {
  f1: 'F1', macro_f1: 'Macro F1', entity_f1: 'Entity F1', recall_at_1_domain: 'R@1',
}

const HEADLINE_KEY: Record<string, string> = {
  event_detection: 'f1',
  event_classification: 'macro_f1',
  evidence_selection: 'recall_at_1_domain',
  named_entity_recognition: 'entity_f1',
  relation_extraction: 'macro_f1',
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

function fmtDate(iso: string | null | undefined): string {
  if (!iso) return '—'
  const d = new Date(iso)
  return isNaN(d.getTime()) ? '—' : d.toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' })
}

function labelList(labels: string[] | string | null): { chips: string[]; note: string | null } {
  if (Array.isArray(labels)) return { chips: labels, note: null }
  if (typeof labels === 'string') return { chips: [], note: labels }
  return { chips: [], note: null }
}

// ── Summary strip ─────────────────────────────────────────────────────────────

function SummaryCard({ label, value, sub, color }: { label: string; value: string; sub?: string; color: string }) {
  return (
    <div className="rounded-xl border border-gray-100 bg-white p-5 shadow-sm">
      <p className="text-xs font-medium text-gray-500 mb-1">{label}</p>
      <p className="text-2xl font-bold" style={{ color }}>{value}</p>
      {sub && <p className="text-[11px] text-gray-400 mt-0.5">{sub}</p>}
    </div>
  )
}

// ── Labels / taxonomy ─────────────────────────────────────────────────────────

function Taxonomy({ labels }: { labels: string[] | string | null }) {
  const [open, setOpen] = useState(false)
  const { chips, note } = labelList(labels)

  // The registry uses this sentinel when labels are learned (NER/RE). When the
  // per-label report is present the backend replaces it with real types; when
  // it is not (a clean clone), show a friendly pointer rather than the raw string.
  if (note) {
    const learned = note.includes('config.json')
    return (
      <p className="text-[11px] text-gray-400 italic">
        {learned ? 'Label taxonomy learned from data — see Eval Reports for the per-label breakdown.' : `Labels: ${note}`}
      </p>
    )
  }
  if (chips.length === 0) return null

  const COLLAPSED = 8
  const shown = open ? chips : chips.slice(0, COLLAPSED)
  const hidden = chips.length - shown.length

  return (
    <div>
      <p className="text-[10px] font-semibold uppercase tracking-wide text-gray-400 mb-1.5">
        Label taxonomy ({chips.length})
      </p>
      <div className="flex flex-wrap gap-1">
        {shown.map(l => (
          <span key={l} className="rounded bg-gray-100 text-gray-600 px-1.5 py-0.5 text-[10px] font-mono">{l}</span>
        ))}
        {hidden > 0 && (
          <button
            onClick={() => setOpen(true)}
            className="rounded bg-indigo-50 text-indigo-600 px-1.5 py-0.5 text-[10px] font-semibold hover:bg-indigo-100"
          >
            +{hidden} more
          </button>
        )}
        {open && chips.length > COLLAPSED && (
          <button
            onClick={() => setOpen(false)}
            className="rounded bg-gray-50 text-gray-500 px-1.5 py-0.5 text-[10px] font-semibold hover:bg-gray-100"
          >
            show less
          </button>
        )}
      </div>
    </div>
  )
}

// ── Registry card ─────────────────────────────────────────────────────────────

function RegistryCard({ m }: { m: PublishedModel }) {
  const headlineKey = HEADLINE_KEY[m.module]
  const headline = headlineKey ? m.metrics[headlineKey] : undefined

  return (
    <div className="rounded-xl border border-green-200 bg-white shadow-sm overflow-hidden">
      {/* Header */}
      <div className="flex items-start gap-4 p-5">
        <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-indigo-50 text-xl">
          {STAGE_EMOJI[m.module] ?? '🤖'}
        </div>

        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <h3 className="text-sm font-bold text-gray-900">{m.display_name}</h3>
            <span className="rounded-full bg-green-50 text-green-700 px-2 py-0.5 text-[10px] font-bold">Published</span>
            <span className="rounded-full bg-indigo-50 text-indigo-700 px-2 py-0.5 text-[10px] font-semibold">{m.stage}</span>
          </div>
          <p className="text-[11px] text-gray-500 mt-1 max-w-xl">{m.summary}</p>
          <div className="mt-1.5 flex items-center gap-2 flex-wrap text-[10px] text-gray-400">
            <span className="font-mono">{m.task}</span>
            <span>·</span>
            <span className="font-mono">{m.base_model}</span>
            <span>·</span>
            {m.languages.map(l => (
              <span key={l} className="rounded bg-gray-100 px-1.5 py-0.5 text-gray-500">{langLabel(l)}</span>
            ))}
          </div>
        </div>

        <div className="shrink-0 flex flex-col items-end gap-1.5">
          {m.hf_url && (
            <a
              href={m.hf_url}
              target="_blank"
              rel="noopener noreferrer"
              className="rounded-lg border border-gray-200 bg-white px-3 py-1.5 text-xs font-semibold text-gray-700 hover:bg-gray-50 hover:border-gray-300 transition-colors"
            >
              🤗 Hugging Face ↗
            </a>
          )}
          {typeof headline === 'number' && (
            <span className="text-[11px] text-gray-400">
              {METRIC_LABELS[headlineKey] ?? headlineKey}{' '}
              <span className="font-bold" style={{ color: scoreColor(headline) }}>{pct(headline)}</span>
            </span>
          )}
        </div>
      </div>

      {/* Body: release facts + taxonomy + code pointers */}
      <div className="border-t border-gray-100 bg-gray-50 px-5 py-4 space-y-3">
        <div className="grid grid-cols-2 gap-x-6 gap-y-1.5 text-[11px] sm:grid-cols-4">
          <div>
            <p className="text-gray-400">HF repository</p>
            <p className="font-mono text-gray-700 truncate">{m.hf_repo ?? '—'}</p>
          </div>
          <div>
            <p className="text-gray-400">Bundle version</p>
            <p className="font-mono text-gray-700">{m.published_version ? m.published_version.slice(0, 12) : '—'}</p>
          </div>
          <div>
            <p className="text-gray-400">Published</p>
            <p className="text-gray-700">{fmtDate(m.published_utc)}</p>
          </div>
          <div>
            <p className="text-gray-400">Format</p>
            <p className="text-gray-700">ONNX INT8</p>
          </div>
        </div>

        <Taxonomy labels={m.labels} />

        {(m.config || m.training_entrypoint) && (
          <div className="pt-1 space-y-0.5 text-[10px] text-gray-400">
            {m.config && <p>config: <code className="text-gray-600">{m.config}</code></p>}
            {m.training_entrypoint && <p>train: <code className="text-gray-600">{m.training_entrypoint}</code></p>}
          </div>
        )}
      </div>
    </div>
  )
}

// ── Main view ─────────────────────────────────────────────────────────────────

export default function MLModelsView() {
  const [data, setData]    = useState<PublishedResponse | null>(null)
  const [loading, setLoad] = useState(true)
  const [error, setError]  = useState<string | null>(null)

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
  const languages = Array.from(new Set(models.flatMap(m => m.languages)))
  const baseModels = Array.from(new Set(models.map(m => m.base_model)))

  return (
    <div className="space-y-6 max-w-5xl">
      {/* Header */}
      <div>
        <h1 className="text-xl font-bold text-gray-900">Model Registry</h1>
        <p className="text-sm text-gray-500 mt-0.5">
          The five published NewsIntel models on Hugging Face, in pipeline order.
        </p>
      </div>

      {/* Summary strip */}
      {models.length > 0 && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <SummaryCard label="Published models" value={String(models.length)} sub="all in production" color="#10B981" />
          <SummaryCard label="Languages" value={languages.map(langLabel).join(' · ') || '—'} color="#374151" />
          <SummaryCard label="Base model" value={baseModels.length === 1 ? 'XLM-R' : String(baseModels.length)} sub={baseModels[0]} color="#6366F1" />
          <SummaryCard label="Serving" value="ONNX INT8" sub="CPU, torch-free" color="#8B5CF6" />
        </div>
      )}

      {/* Provenance note — links the registry to the evaluation page */}
      <div className="rounded-lg border border-gray-200 bg-white px-4 py-3 text-xs text-gray-500">
        The GitHub repository is the engineering source of truth; weights live in the five
        Hugging Face repositories. This registry is generated from{' '}
        <code className="bg-gray-100 px-1 rounded">model_registry.yaml</code>. For test-set
        metrics and per-label breakdowns, see <strong>Eval Reports</strong>.
      </div>

      {/* Registry cards */}
      {models.length === 0 ? (
        <div className="rounded-xl border border-dashed border-gray-200 p-12 text-center text-sm text-gray-400">
          No models found in the registry.
          <p className="mt-1 text-xs">
            Expected <code className="bg-gray-100 px-1 rounded">model_registry.yaml</code> at the repository root.
          </p>
        </div>
      ) : (
        <div className="space-y-4">
          {models.map(m => <RegistryCard key={m.module} m={m} />)}
        </div>
      )}
    </div>
  )
}
