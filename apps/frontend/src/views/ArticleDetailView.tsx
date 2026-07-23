'use client'
import { useState, useEffect } from 'react'
import { useRouter } from 'next/navigation'
import type { ArticleDetail, EventDetail, EventEntityDetail, EventEvidenceDetail, PipelineLogDetail } from '../types'
import PipelineStatusBadge from '../components/ui/PipelineStatusBadge'

function fmt(dt: string | null | undefined, opts?: Intl.DateTimeFormatOptions) {
  if (!dt) return '—'
  return new Date(dt).toLocaleDateString('en-GB', {
    day: '2-digit', month: 'short', year: 'numeric', ...opts,
  })
}

function fmtMs(ms: number | null | undefined) {
  if (ms == null) return null
  if (ms < 1000) return `${ms}ms`
  return `${(ms / 1000).toFixed(1)}s`
}

// ─── Timeline ───────────────────────────────────────────────────────────────

type StageStatus = 'done' | 'rejected' | 'error' | 'skipped' | 'pending'

interface TimelineStep {
  id: string
  label: string
  status: StageStatus
  detail?: string
  sublabel?: string
}

function buildTimeline(article: ArticleDetail): TimelineStep[] {
  const log = article.pipeline_log
  const steps: TimelineStep[] = []

  // Step 1: Created
  steps.push({
    id: 'created',
    label: 'Article Created',
    status: 'done',
    detail: `Added to database on ${fmt(article.created_at)}`,
    sublabel: `${article.word_count?.toLocaleString() ?? '?'} words · ${article.language ?? 'unknown lang'}`,
  })

  if (!log) {
    steps.push({ id: 'pipeline', label: 'Pipeline', status: 'pending', detail: 'Not yet processed' })
    return steps
  }

  // Step 2: Prefilter
  const prefilterPassed = log.status !== 'filtered'
  if (log.status === 'filtered') {
    steps.push({
      id: 'prefilter',
      label: 'Prefilter',
      status: 'rejected',
      detail: 'Rejected — did not match any event keywords or embeddings',
      sublabel: log.prefilter_types?.length ? `Checked types: ${log.prefilter_types.join(', ')}` : undefined,
    })
    return steps
  }

  const prefilterDetail = log.prefilter_types?.length
    ? `Matched types: ${log.prefilter_types.join(', ')}`
    : 'Passed keyword / embedding filter'
  steps.push({ id: 'prefilter', label: 'Prefilter', status: 'done', detail: prefilterDetail })

  // Step 3: Pass 1 — Classification
  if (log.last_stage === 'prefilter') {
    steps.push({ id: 'pass1', label: 'Pass 1 — Classify', status: 'pending', detail: 'Not reached' })
    return steps
  }

  if (log.status === 'no_event') {
    steps.push({
      id: 'pass1',
      label: 'Pass 1 — Classify',
      status: 'rejected',
      detail: 'No reportable event found in article',
    })
    return steps
  }

  if (log.status === 'error' && (log.last_stage === 'pass1' || log.last_stage == null)) {
    steps.push({
      id: 'pass1',
      label: 'Pass 1 — Classify',
      status: 'error',
      detail: log.error_message ?? 'Unknown error',
    })
    return steps
  }

  const pass1Detail = log.pass1_event_types?.length
    ? `Identified: ${log.pass1_event_types.join(', ')}`
    : 'Event types identified'
  steps.push({ id: 'pass1', label: 'Pass 1 — Classify', status: 'done', detail: pass1Detail })

  // Step 4: Pass 2 — Extract
  if (log.status === 'error' && log.last_stage === 'pass2') {
    steps.push({
      id: 'pass2',
      label: 'Pass 2 — Extract',
      status: 'error',
      detail: log.error_message ?? 'Unknown error',
    })
    return steps
  }

  steps.push({
    id: 'pass2',
    label: 'Pass 2 — Extract',
    status: 'done',
    detail: `Extracted ${log.events_saved} event${log.events_saved !== 1 ? 's' : ''}`,
    sublabel: fmtMs(log.processing_ms) ? `Processing time: ${fmtMs(log.processing_ms)}` : undefined,
  })

  // Step 5: Events saved
  steps.push({
    id: 'events',
    label: 'Events Saved',
    status: log.events_saved > 0 ? 'done' : 'rejected',
    detail: log.events_saved > 0
      ? `${log.events_saved} event${log.events_saved !== 1 ? 's' : ''} saved to database`
      : 'No events were persisted',
  })

  return steps
}

function TimelineIcon({ status }: { status: StageStatus }) {
  const base = 'w-7 h-7 rounded-full flex items-center justify-center flex-shrink-0 text-xs font-bold'
  if (status === 'done')
    return <div className={`${base} bg-green-100 text-green-600`}>✓</div>
  if (status === 'rejected')
    return <div className={`${base} bg-orange-100 text-orange-500`}>✕</div>
  if (status === 'error')
    return <div className={`${base} bg-red-100 text-red-500`}>!</div>
  if (status === 'pending')
    return <div className={`${base} bg-gray-100 text-gray-400`}>○</div>
  return <div className={`${base} bg-gray-50 text-gray-300`}>–</div>
}

function PipelineTimeline({ article }: { article: ArticleDetail }) {
  const steps = buildTimeline(article)

  return (
    <div className="space-y-0">
      {steps.map((step, i) => (
        <div key={step.id} className="flex gap-3">
          {/* Left: icon + connector */}
          <div className="flex flex-col items-center">
            <TimelineIcon status={step.status} />
            {i < steps.length - 1 && (
              <div className="w-px flex-1 my-1 bg-gray-100" style={{ minHeight: 16 }} />
            )}
          </div>
          {/* Right: content */}
          <div className={`pb-4 ${i === steps.length - 1 ? '' : ''}`}>
            <p className={`text-xs font-semibold ${
              step.status === 'done' ? 'text-gray-800' :
              step.status === 'rejected' ? 'text-orange-600' :
              step.status === 'error' ? 'text-red-600' :
              'text-gray-400'
            }`}>{step.label}</p>
            {step.detail && (
              <p className="mt-0.5 text-[11px] text-gray-500">{step.detail}</p>
            )}
            {step.sublabel && (
              <p className="mt-0.5 text-[10px] text-gray-400">{step.sublabel}</p>
            )}
          </div>
        </div>
      ))}
    </div>
  )
}

// ─── Events ─────────────────────────────────────────────────────────────────

const EVENT_TYPE_COLORS: Record<string, { bg: string; text: string; border: string }> = {
  accident:    { bg: 'bg-orange-50', text: 'text-orange-700', border: 'border-orange-100' },
  crime:       { bg: 'bg-red-50',    text: 'text-red-700',    border: 'border-red-100'    },
  disaster:    { bg: 'bg-blue-50',   text: 'text-blue-700',   border: 'border-blue-100'   },
  crop_report: { bg: 'bg-green-50',  text: 'text-green-700',  border: 'border-green-100'  },
  unknown:     { bg: 'bg-gray-50',   text: 'text-gray-600',   border: 'border-gray-100'   },
}

const ENTITY_TYPE_COLORS: Record<string, string> = {
  person:       'bg-purple-50 text-purple-700',
  organization: 'bg-blue-50 text-blue-700',
  vehicle:      'bg-orange-50 text-orange-700',
  location:     'bg-teal-50 text-teal-700',
  weapon:       'bg-red-50 text-red-700',
}

function EntityChip({ entity }: { entity: EventEntityDetail }) {
  const color = ENTITY_TYPE_COLORS[entity.entity_type.toLowerCase()] ?? 'bg-gray-50 text-gray-600'
  return (
    <div className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] ${color}`}>
      <span className="font-medium">{entity.entity_name}</span>
      {entity.role && <span className="opacity-60">· {entity.role}</span>}
      {entity.confidence != null && (
        <span className="opacity-50">{(Number(entity.confidence) * 100).toFixed(0)}%</span>
      )}
    </div>
  )
}

function EvidenceRow({ ev }: { ev: EventEvidenceDetail }) {
  return (
    <div className="rounded-lg bg-gray-50 p-2.5 space-y-1">
      <div className="flex items-center gap-2">
        <span className="text-[10px] font-semibold text-gray-500 uppercase tracking-wide">
          {ev.field_name ?? 'field'}
        </span>
        {ev.extracted_value != null && (
          <span className="rounded bg-white border border-gray-200 px-1.5 py-0.5 text-[11px] font-semibold text-gray-800">
            {ev.extracted_value}
          </span>
        )}
        {ev.confidence != null && (
          <span className="ml-auto text-[10px] text-gray-400">
            {(Number(ev.confidence) * 100).toFixed(0)}%
          </span>
        )}
      </div>
      {ev.evidence_sentence && (
        <p className="text-[11px] text-gray-500 italic leading-relaxed">
          &ldquo;{ev.evidence_sentence}&rdquo;
        </p>
      )}
    </div>
  )
}

// Always shows all relevant dimensions; null values render as "—"
type MetricDef = { label: string; value: number | string | null; active: string; span?: number }

function getMetricDefs(event: EventDetail): MetricDef[] {
  switch (event.event_type) {
    case 'accident':
      return [
        { label: 'Deaths',   value: event.death_count,    active: 'bg-red-50 text-red-700' },
        { label: 'Injured',  value: event.injury_count,   active: 'bg-orange-50 text-orange-700' },
        { label: 'Missing',  value: event.affected_count, active: 'bg-yellow-50 text-yellow-700' },
        { label: 'Vehicles', value: event.vehicle_count,  active: 'bg-gray-100 text-gray-700' },
      ]
    case 'disaster':
      return [
        { label: 'Deaths',            value: event.death_count,    active: 'bg-red-50 text-red-700' },
        { label: 'Injured',           value: event.injury_count,   active: 'bg-orange-50 text-orange-700' },
        { label: 'Affected',          value: event.affected_count, active: 'bg-yellow-50 text-yellow-700' },
        { label: 'Displaced',         value: event.victim_count,   active: 'bg-blue-50 text-blue-700' },
        { label: 'Damage',            value: event.money_amount,   active: 'bg-amber-50 text-amber-700', span: 2 },
      ]
    case 'crime':
      return [
        { label: 'Victims',  value: event.victim_count,  active: 'bg-red-50 text-red-700' },
        { label: 'Suspects', value: event.suspect_count, active: 'bg-purple-50 text-purple-700' },
        { label: 'Arrested', value: event.arrest_count,  active: 'bg-blue-50 text-blue-700' },
        { label: 'Weapons',  value: event.vehicle_count, active: 'bg-gray-100 text-gray-700' },
      ]
    case 'crop_report':
      return []
    default:
      return [
        { label: 'Deaths',   value: event.death_count,    active: 'bg-red-50 text-red-700' },
        { label: 'Injured',  value: event.injury_count,   active: 'bg-orange-50 text-orange-700' },
        { label: 'Affected', value: event.affected_count, active: 'bg-yellow-50 text-yellow-700' },
      ]
  }
}

function EventCard({ event }: { event: EventDetail }) {
  const [showEvidence, setShowEvidence] = useState(false)
  const colors = EVENT_TYPE_COLORS[event.event_type] ?? EVENT_TYPE_COLORS.unknown
  const metricDefs = getMetricDefs(event)

  const locationParts = [event.district, event.upazila, event.division, event.country].filter(Boolean)

  // Group entities by type
  const entityGroups: Record<string, EventEntityDetail[]> = {}
  for (const e of event.entities ?? []) {
    const t = e.entity_type.toLowerCase()
    ;(entityGroups[t] ??= []).push(e)
  }

  return (
    <div className={`rounded-xl border bg-white overflow-hidden ${colors.border}`}>
      {/* Header bar */}
      <div className={`px-4 py-2.5 flex items-center justify-between gap-2 ${colors.bg}`}>
        <div className="flex items-center gap-2">
          <span className={`text-xs font-bold ${colors.text}`}>{event.event_type.replace('_', ' ').toUpperCase()}</span>
          {event.event_subtype && (
            <span className={`text-[11px] ${colors.text} opacity-70`}>· {event.event_subtype}</span>
          )}
        </div>
        <div className="flex items-center gap-2">
          {event.confidence != null && (
            <span className={`text-[10px] font-semibold ${colors.text} opacity-70`}>
              {(Number(event.confidence) * 100).toFixed(0)}% confidence
            </span>
          )}
          {event.extraction_model && (
            <span className="rounded bg-white/60 px-1.5 py-0.5 text-[10px] font-mono text-gray-500">
              {event.extraction_model}
            </span>
          )}
        </div>
      </div>

      <div className="p-4 space-y-4">
        {/* Summary */}
        {event.summary && (
          <p className="text-xs text-gray-700 leading-relaxed">{event.summary}</p>
        )}

        {/* Date + Location row */}
        <div className="flex flex-wrap gap-2">
          {event.event_date && (
            <div className="flex items-center gap-1.5 rounded-lg bg-gray-50 px-2.5 py-1.5">
              <span className="text-[10px] text-gray-400 font-medium">DATE</span>
              <span className="text-xs font-semibold text-gray-700">{fmt(event.event_date)}</span>
              {event.event_date_confidence != null && (
                <span className="text-[10px] text-gray-400">
                  ({(Number(event.event_date_confidence) * 100).toFixed(0)}%)
                </span>
              )}
            </div>
          )}
          {locationParts.length > 0 && (
            <div className="flex items-center gap-1.5 rounded-lg bg-gray-50 px-2.5 py-1.5">
              <span className="text-[10px] text-gray-400 font-medium">LOCATION</span>
              <span className="text-xs font-semibold text-gray-700">{locationParts.join(', ')}</span>
            </div>
          )}
          {event.location_text && locationParts.length === 0 && (
            <div className="flex items-center gap-1.5 rounded-lg bg-gray-50 px-2.5 py-1.5">
              <span className="text-[10px] text-gray-400 font-medium">LOCATION</span>
              <span className="text-xs font-semibold text-gray-700">{event.location_text}</span>
            </div>
          )}
          {event.latitude != null && event.longitude != null && (
            <div className="flex items-center gap-1.5 rounded-lg bg-gray-50 px-2.5 py-1.5">
              <span className="text-[10px] text-gray-400 font-medium">COORDS</span>
              <span className="text-xs font-mono text-gray-600">
                {Number(event.latitude).toFixed(4)}, {Number(event.longitude).toFixed(4)}
              </span>
            </div>
          )}
        </div>

        {/* Metrics */}
        {metricDefs.length > 0 && (
          <div className="grid grid-cols-4 gap-2">
            {metricDefs.map(({ label, value, active, span }) => {
              const hasValue = value != null
              return (
                <div
                  key={label}
                  className={`rounded-lg px-2 py-2 text-center ${hasValue ? active : 'bg-gray-50'}`}
                  style={span ? { gridColumn: `span ${span}` } : {}}
                >
                  <p className={`text-base font-bold leading-tight ${hasValue ? '' : 'text-gray-300'}`}>
                    {hasValue
                      ? (typeof value === 'number' ? value.toLocaleString() : value)
                      : '—'}
                  </p>
                  <p className={`text-[10px] font-medium mt-0.5 ${hasValue ? 'opacity-70' : 'text-gray-300'}`}>
                    {label}
                  </p>
                </div>
              )
            })}
          </div>
        )}

        {/* Entities */}
        {Object.keys(entityGroups).length > 0 && (
          <div className="space-y-2">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-gray-400">Entities</p>
            {Object.entries(entityGroups).map(([type, entities]) => (
              <div key={type} className="space-y-1">
                <p className="text-[10px] text-gray-400 capitalize">{type}</p>
                <div className="flex flex-wrap gap-1.5">
                  {entities.map(e => <EntityChip key={e.id} entity={e} />)}
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Evidence toggle */}
        {(event.evidence ?? []).length > 0 && (
          <div className="space-y-2">
            <button
              onClick={() => setShowEvidence(v => !v)}
              className="flex items-center gap-1 text-[11px] font-medium text-gray-400 hover:text-gray-600"
            >
              <span>{showEvidence ? '▾' : '▸'}</span>
              Evidence ({event.evidence.length} field{event.evidence.length !== 1 ? 's' : ''})
            </button>
            {showEvidence && (
              <div className="space-y-1.5">
                {event.evidence.map(ev => <EvidenceRow key={ev.id} ev={ev} />)}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

// ─── Action buttons ──────────────────────────────────────────────────────────

function ProcessNowButton({ articleId, onDone }: { articleId: number; onDone: () => void }) {
  const [state, setState] = useState<'idle' | 'confirm' | 'running'>('idle')
  const [status, setStatus] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function handleProcess() {
    setState('running')
    setStatus(null)
    setError(null)
    try {
      const r = await fetch(`/api/articles/${articleId}/process`, { method: 'POST' })
      if (!r.ok) throw new Error(`HTTP ${r.status}`)
      const d = await r.json()
      setStatus(d.status)
      onDone()
    } catch (e) {
      setError(String(e))
      setState('confirm')
    }
  }

  if (state === 'idle') {
    return (
      <button
        onClick={() => setState('confirm')}
        className="rounded-lg border border-[#465FFF] px-3 py-2 text-xs font-medium text-[#465FFF] hover:bg-blue-50 transition-colors"
      >
        ▶ Process Now
      </button>
    )
  }

  if (state === 'running') {
    return (
      <div className="flex items-center gap-2 rounded-lg border border-blue-200 bg-blue-50 px-3 py-2">
        <span className="inline-block w-3 h-3 rounded-full bg-blue-400 animate-pulse" />
        <span className="text-xs text-blue-700">Processing… (this may take 10–30s)</span>
      </div>
    )
  }

  return (
    <div className="flex items-center gap-2 rounded-lg border border-blue-200 bg-blue-50 px-3 py-2">
      <span className="text-xs text-blue-700">Run pipeline now &amp; reload on completion?</span>
      <button
        onClick={handleProcess}
        className="rounded px-2 py-0.5 text-xs font-semibold bg-[#465FFF] text-white hover:bg-blue-700"
      >
        Run
      </button>
      <button
        onClick={() => setState('idle')}
        className="rounded px-2 py-0.5 text-xs text-gray-500 hover:bg-gray-100"
      >
        Cancel
      </button>
      {error && <span className="text-xs text-red-600">{error}</span>}
    </div>
  )
}

function RequeueButton({ articleId, onDone }: { articleId: number; onDone: () => void }) {
  const [loading, setLoading] = useState(false)
  const [confirm, setConfirm] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function handleRequeue() {
    setLoading(true)
    setError(null)
    try {
      const r = await fetch(`/api/articles/${articleId}/requeue`, { method: 'POST' })
      if (!r.ok) throw new Error(`HTTP ${r.status}`)
      setConfirm(false)
      onDone()
    } catch (e) {
      setError(String(e))
    } finally {
      setLoading(false)
    }
  }

  if (!confirm) {
    return (
      <button
        onClick={() => setConfirm(true)}
        className="rounded-lg border border-gray-200 px-3 py-2 text-xs font-medium text-gray-600 hover:border-gray-300 hover:text-gray-800 transition-colors"
      >
        ↺ Requeue
      </button>
    )
  }

  return (
    <div className="flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2">
      <span className="text-xs text-amber-700">Send to background queue?</span>
      <button
        onClick={handleRequeue}
        disabled={loading}
        className="rounded px-2 py-0.5 text-xs font-semibold bg-amber-500 text-white hover:bg-amber-600 disabled:opacity-50"
      >
        {loading ? '…' : 'Confirm'}
      </button>
      <button
        onClick={() => setConfirm(false)}
        className="rounded px-2 py-0.5 text-xs text-gray-500 hover:bg-gray-100"
      >
        Cancel
      </button>
      {error && <span className="text-xs text-red-600">{error}</span>}
    </div>
  )
}

// ─── Main view ───────────────────────────────────────────────────────────────

export default function ArticleDetailView({ id }: { id: number }) {
  const router = useRouter()
  const [article, setArticle] = useState<ArticleDetail | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [bodyExpanded, setBodyExpanded] = useState(false)

  async function load() {
    setLoading(true)
    try {
      const r = await fetch(`/api/articles/${id}/detail`)
      if (!r.ok) throw new Error(`HTTP ${r.status}`)
      const d: ArticleDetail = await r.json()
      setArticle(d)
      setError(null)
    } catch (e) {
      setError(String(e))
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { load() }, [id])

  if (loading) {
    return (
      <div className="space-y-4">
        <div className="h-6 w-48 rounded bg-gray-100 animate-pulse" />
        <div className="grid grid-cols-3 gap-4">
          {Array.from({ length: 3 }).map((_, i) => (
            <div key={i} className="h-32 rounded-xl bg-gray-100 animate-pulse" />
          ))}
        </div>
      </div>
    )
  }

  if (error) {
    return (
      <div className="rounded-lg bg-red-50 px-4 py-3 text-sm text-red-700">
        {error}
        <button onClick={load} className="ml-3 text-red-500 underline text-xs">Retry</button>
      </div>
    )
  }

  if (!article) return null

  const log = article.pipeline_log

  return (
    <div className="space-y-5">
      {/* Back + header */}
      <div className="flex items-start justify-between gap-3">
        <div>
          <button
            onClick={() => router.back()}
            className="mb-2 flex items-center gap-1 text-xs text-gray-400 hover:text-gray-600"
          >
            ← Back to articles
          </button>
          <h1 className="text-base font-semibold text-gray-900 max-w-3xl leading-snug">
            {article.title ?? <span className="italic text-gray-400">No title</span>}
          </h1>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-[11px] text-gray-400">
            {article.source && <span className="rounded bg-gray-100 px-1.5 py-0.5 font-medium text-gray-600">{article.source}</span>}
            {article.language && <span className="rounded bg-gray-100 px-1.5 py-0.5 font-mono">{article.language}</span>}
            {article.published_at && <span>{fmt(article.published_at)}</span>}
            {article.word_count && <span>{article.word_count.toLocaleString()} words</span>}
            {log && <PipelineStatusBadge status={log.status as any} />}
          </div>
        </div>

        <div className="flex items-center gap-2 flex-shrink-0">
          <ProcessNowButton articleId={article.id} onDone={load} />
          <RequeueButton articleId={article.id} onDone={load} />
          {article.url && (
            <a
              href={article.url}
              target="_blank"
              rel="noopener noreferrer"
              className="rounded-lg border border-gray-200 px-3 py-2 text-xs font-medium text-gray-600 hover:border-blue-300 hover:text-blue-600 transition-colors"
            >
              Open URL ↗
            </a>
          )}
        </div>
      </div>

      {/* Main grid: timeline + events | metadata + body */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[1fr_320px]">
        {/* Left column */}
        <div className="space-y-5">
          {/* Pipeline Timeline */}
          <section className="rounded-xl border border-gray-100 bg-white p-5 shadow-sm">
            <h2 className="mb-4 text-xs font-semibold uppercase tracking-wider text-gray-400">
              Pipeline Timeline
            </h2>
            <PipelineTimeline article={article} />
          </section>

          {/* Extracted Events */}
          {article.events.length > 0 && (
            <section>
              <h2 className="mb-3 text-xs font-semibold uppercase tracking-wider text-gray-400">
                Extracted Events ({article.events.length})
              </h2>
              <div className="space-y-3">
                {article.events.map(e => <EventCard key={e.id} event={e} />)}
              </div>
            </section>
          )}

          {/* Article Body */}
          <section className="rounded-xl border border-gray-100 bg-white p-5 shadow-sm">
            <div className="flex items-center justify-between mb-3">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-gray-400">Article Body</h2>
              <button
                onClick={() => setBodyExpanded(v => !v)}
                className="text-[11px] text-blue-500 hover:text-blue-700"
              >
                {bodyExpanded ? 'Collapse' : 'Expand'}
              </button>
            </div>
            <div
              className={`text-xs text-gray-700 leading-relaxed whitespace-pre-wrap overflow-hidden transition-all ${
                bodyExpanded ? '' : 'max-h-48'
              }`}
              style={bodyExpanded ? {} : { maskImage: 'linear-gradient(to bottom, black 60%, transparent 100%)' }}
            >
              {article.body}
            </div>
            {!bodyExpanded && (
              <button
                onClick={() => setBodyExpanded(true)}
                className="mt-2 text-[11px] text-blue-500 hover:text-blue-700"
              >
                Show full article
              </button>
            )}
          </section>
        </div>

        {/* Right column: metadata */}
        <div className="space-y-4">
          {/* Article metadata */}
          <section className="rounded-xl border border-gray-100 bg-white p-4 shadow-sm space-y-3">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-gray-400">Metadata</h2>
            {[
              ['ID', String(article.id)],
              ['External ID', article.external_id ?? '—'],
              ['Source', article.source ?? '—'],
              ['Source type', article.source_type ?? '—'],
              ['Language', article.language ?? '—'],
              ['Published', fmt(article.published_at)],
              ['Created', fmt(article.created_at)],
              ['Updated', fmt(article.updated_at)],
              ['Word count', article.word_count?.toLocaleString() ?? '—'],
              ['Author', article.author ?? '—'],
              ['Section', article.section ?? '—'],
            ].map(([k, v]) => (
              <div key={k} className="flex items-start justify-between gap-2">
                <span className="text-[11px] text-gray-400 flex-shrink-0">{k}</span>
                <span className="text-[11px] text-gray-700 text-right font-medium break-all">{v}</span>
              </div>
            ))}
            {article.tags && article.tags.length > 0 && (
              <div>
                <span className="text-[11px] text-gray-400 block mb-1">Tags</span>
                <div className="flex flex-wrap gap-1">
                  {article.tags.map(t => (
                    <span key={t} className="rounded bg-gray-100 px-1.5 py-0.5 text-[10px] text-gray-600">{t}</span>
                  ))}
                </div>
              </div>
            )}
          </section>

          {/* Pipeline log details */}
          {log && (
            <section className="rounded-xl border border-gray-100 bg-white p-4 shadow-sm space-y-3">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-gray-400">Pipeline Log</h2>
              {[
                ['Status', <PipelineStatusBadge key="s" status={log.status as any} />],
                ['Last stage', log.last_stage ?? '—'],
                ['Events saved', String(log.events_saved)],
                ['Processing', fmtMs(log.processing_ms) ?? '—'],
                ['Processed', fmt(log.updated_at)],
              ].map(([k, v]) => (
                <div key={String(k)} className="flex items-start justify-between gap-2">
                  <span className="text-[11px] text-gray-400 flex-shrink-0">{k}</span>
                  <span className="text-[11px] text-gray-700 text-right font-medium">{v}</span>
                </div>
              ))}
              {log.error_message && (
                <div>
                  <span className="text-[11px] text-gray-400 block mb-1">Error</span>
                  <p className="text-[11px] text-red-600 bg-red-50 rounded p-2 break-words">{log.error_message}</p>
                </div>
              )}
              {log.prefilter_types && log.prefilter_types.length > 0 && (
                <div>
                  <span className="text-[11px] text-gray-400 block mb-1">Prefilter types</span>
                  <div className="flex flex-wrap gap-1">
                    {log.prefilter_types.map(t => (
                      <span key={t} className="rounded bg-blue-50 px-1.5 py-0.5 text-[10px] text-blue-600">{t}</span>
                    ))}
                  </div>
                </div>
              )}
              {log.pass1_event_types && log.pass1_event_types.length > 0 && (
                <div>
                  <span className="text-[11px] text-gray-400 block mb-1">Pass 1 types</span>
                  <div className="flex flex-wrap gap-1">
                    {log.pass1_event_types.map(t => (
                      <span key={t} className="rounded bg-purple-50 px-1.5 py-0.5 text-[10px] text-purple-600">{t}</span>
                    ))}
                  </div>
                </div>
              )}
            </section>
          )}
        </div>
      </div>
    </div>
  )
}
