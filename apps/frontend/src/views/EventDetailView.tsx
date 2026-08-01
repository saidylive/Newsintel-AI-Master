'use client'
import { useState, useEffect, useCallback } from 'react'
import { useRouter } from 'next/navigation'
import Spinner from '../components/ui/Spinner'
import ErrorBox from '../components/ui/ErrorBox'
import { TYPE_CONFIG, BRAND_COLOR } from '../constants/theme'

// ── Types ─────────────────────────────────────────────────────────────────

interface Member {
  article_id: string
  source: string
  published_at: string | null
  summary: string
  confidence: number
}
interface Evidence {
  article_id: string
  field: string
  text: string
}
interface Entity {
  entity_type?: string
  // The promotion payload uses `entity_name`; older shapes used `name`.
  entity_name?: string
  name?: string
  role?: string
}
interface NumericValue {
  metric_name: string
  value: number
  unit?: string | null
  published_at?: string | null
}
interface EventFull {
  incident_id: string
  event_type: string
  subtype: string | null
  canonical_date: string | null
  earliest_published_at: string | null
  latest_published_at: string | null
  country: string | null
  division: string | null
  district: string | null
  upazila: string | null
  location_text: string | null
  latitude: number | null
  longitude: number | null
  summary: string | null
  member_count: number
  top_confidence: number
  extraction_model: string | null
  source_publishers: string[]
  members: Member[]
  evidence: Evidence[]
  entities: Entity[]
  numeric_values: NumericValue[]
}

interface ArticleContent {
  article_id: string
  title: string | null
  body: string | null
}

// ── Constants ─────────────────────────────────────────────────────────────

const METRIC_LABELS: Record<string, { label: string; icon: string; color: string }> = {
  death_count:     { label: 'Deaths',    icon: '💀', color: '#EF4444' },
  injury_count:    { label: 'Injured',   icon: '🏥', color: '#F59E0B' },
  arrested_count:  { label: 'Arrested',  icon: '⛓️',  color: '#8B5CF6' },
  victim_count:    { label: 'Victims',   icon: '🧑',  color: '#F97316' },
  displaced_count: { label: 'Displaced', icon: '🏚️',  color: '#3B82F6' },
  affected_count:  { label: 'Affected',  icon: '👥',  color: '#6B7280' },
  suspect_count:   { label: 'Suspects',  icon: '🕵️',  color: '#A78BFA' },
  missing_count:   { label: 'Missing',   icon: '❓',  color: '#64748B' },
  vehicle_count:   { label: 'Vehicles',  icon: '🚌',  color: '#0EA5E9' },
}

// ── Helpers ────────────────────────────────────────────────────────────────

function fmt(dt: string | null | undefined) {
  if (!dt) return '—'
  return new Date(dt).toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' })
}

/**
 * Split `text` into segments, wrapping any matches of `sentences` in
 * highlight spans. Returns an array of {text, highlighted} pairs.
 */
function buildSegments(body: string, sentences: string[]) {
  type Seg = { text: string; highlighted: boolean }
  let segs: Seg[] = [{ text: body, highlighted: false }]

  for (const sentence of sentences) {
    if (!sentence.trim()) continue
    const newSegs: Seg[] = []
    for (const seg of segs) {
      if (seg.highlighted) { newSegs.push(seg); continue }
      const lower = seg.text.toLowerCase()
      const idx   = lower.indexOf(sentence.toLowerCase())
      if (idx === -1) { newSegs.push(seg); continue }
      if (idx > 0) newSegs.push({ text: seg.text.slice(0, idx), highlighted: false })
      newSegs.push({ text: seg.text.slice(idx, idx + sentence.length), highlighted: true })
      if (idx + sentence.length < seg.text.length)
        newSegs.push({ text: seg.text.slice(idx + sentence.length), highlighted: false })
    }
    segs = newSegs
  }
  return segs
}

// ── Sub-components ────────────────────────────────────────────────────────

function MetricCard({ label, icon, value, color }: { label: string; icon: string; value: number; color: string }) {
  return (
    <div className="rounded-xl border border-gray-100 bg-white p-4 shadow-sm flex items-center gap-3">
      <div className="text-2xl">{icon}</div>
      <div>
        <p className="text-xs text-gray-500 font-medium">{label}</p>
        <p className="text-xl font-bold" style={{ color }}>{value.toLocaleString()}</p>
      </div>
    </div>
  )
}

function HighlightedBody({ body, sentences }: { body: string; sentences: string[] }) {
  const segs = buildSegments(body, sentences)
  return (
    <p className="whitespace-pre-wrap text-sm text-gray-700 leading-relaxed">
      {segs.map((s, i) =>
        s.highlighted ? (
          <mark
            key={i}
            className="rounded px-0.5 font-medium"
            style={{ background: '#FEF08A', color: '#713F12' }}
          >
            {s.text}
          </mark>
        ) : (
          <span key={i}>{s.text}</span>
        ),
      )}
    </p>
  )
}

function ArticleCollapsible({
  member,
  evidenceSentences,
}: {
  member: Member
  evidenceSentences: string[]
}) {
  const [open, setOpen]       = useState(false)
  const [content, setContent] = useState<ArticleContent | null>(null)
  const [loading, setLoading] = useState(false)
  const [fetchErr, setFetchErr] = useState<string | null>(null)

  const loadContent = useCallback(async () => {
    if (content || loading) return
    setLoading(true)
    try {
      const res = await fetch(`/api/articles/by-external/${encodeURIComponent(member.article_id)}`)
      if (!res.ok) throw new Error(`${res.status}`)
      setContent(await res.json())
    } catch (e: unknown) {
      setFetchErr(e instanceof Error ? e.message : String(e))
    } finally {
      setLoading(false)
    }
  }, [member.article_id, content, loading])

  function toggle() {
    if (!open) loadContent()
    setOpen((o) => !o)
  }

  return (
    <div className="rounded-xl border border-gray-100 bg-white shadow-sm overflow-hidden">
      {/* ── Article header row ── */}
      <div className="flex items-start gap-4 p-4">
        <div className="flex-1 min-w-0">
          <p className="text-xs text-gray-400 font-medium mb-1">
            {member.source} · {fmt(member.published_at)}
            <span
              className="ml-2 font-bold"
              style={{ color: member.confidence >= 0.85 ? '#10B981' : '#F59E0B' }}
            >
              {Math.round(member.confidence * 100)}% conf
            </span>
          </p>
          <p className="text-sm text-gray-700 leading-relaxed">{member.summary}</p>
          <p className="mt-1 text-[10px] text-gray-400 font-mono truncate">{member.article_id}</p>
        </div>
        {/* Expand / collapse button */}
        <button
          onClick={toggle}
          className="shrink-0 flex items-center gap-1.5 rounded-lg border border-gray-200 px-3 py-1.5 text-xs font-medium text-gray-600 hover:bg-gray-50 transition-colors"
        >
          {open ? '▲ Hide' : '▼ Full article'}
          {evidenceSentences.length > 0 && (
            <span
              className="rounded-full px-1.5 py-0.5 text-[10px] font-bold"
              style={{ background: '#FEF08A', color: '#713F12' }}
            >
              {evidenceSentences.length} highlighted
            </span>
          )}
        </button>
      </div>

      {/* ── Collapsible full content ── */}
      {open && (
        <div className="border-t border-gray-100 bg-gray-50 px-4 py-4">
          {loading && (
            <p className="text-sm text-gray-400 animate-pulse">Loading article content…</p>
          )}
          {fetchErr && (
            <p className="text-sm text-red-500">Failed to load: {fetchErr}</p>
          )}
          {content && (
            <div className="space-y-3">
              {/* Legend */}
              {evidenceSentences.length > 0 && (
                <div className="flex items-center gap-2 text-xs text-gray-500">
                  <mark className="rounded px-1.5 py-0.5 font-medium" style={{ background: '#FEF08A', color: '#713F12' }}>
                    Yellow highlight
                  </mark>
                  = evidence sentences used by LLM ({evidenceSentences.length})
                </div>
              )}
              {/* Title */}
              {content.title && (
                <div>
                  <p className="text-[10px] font-semibold uppercase tracking-wide text-gray-400 mb-1">Title</p>
                  <p className="text-sm font-semibold text-gray-800">{content.title}</p>
                </div>
              )}
              {/* Body */}
              {content.body && (
                <div>
                  <p className="text-[10px] font-semibold uppercase tracking-wide text-gray-400 mb-1">Body</p>
                  <div className="max-h-96 overflow-y-auto rounded-lg border border-gray-200 bg-white p-4">
                    <HighlightedBody body={content.body} sentences={evidenceSentences} />
                  </div>
                </div>
              )}
              {!content.body && !content.title && (
                <p className="text-sm text-gray-400">No content available.</p>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

// ── Main view ─────────────────────────────────────────────────────────────

export default function EventDetailView({ id }: { id: string }) {
  const router = useRouter()
  const [event, setEvent]   = useState<EventFull | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError]   = useState<string | null>(null)

  useEffect(() => {
    setLoading(true)
    fetch(`/staging/events/${encodeURIComponent(id)}`)
      .then((r) => {
        if (!r.ok) throw new Error(`Event not found (${r.status})`)
        return r.json() as Promise<EventFull>
      })
      .then(setEvent)
      .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => setLoading(false))
  }, [id])

  if (loading) return <Spinner />
  if (error)   return <ErrorBox message={error} />
  if (!event)  return <ErrorBox message="Event not found." />

  const cfg = TYPE_CONFIG[event.event_type] ?? { color: '#9CA3AF', icon: '●', label: event.event_type }
  const location = [event.district, event.upazila, event.division, event.country]
    .filter(Boolean).join(', ') || event.location_text || 'Unknown location'

  // Aggregate numeric values: max per metric_name
  const metricMap: Record<string, number> = {}
  for (const nv of event.numeric_values ?? []) {
    metricMap[nv.metric_name] = Math.max(metricMap[nv.metric_name] ?? 0, nv.value)
  }
  const metricCards = Object.entries(METRIC_LABELS)
    .filter(([k]) => (metricMap[k] ?? 0) > 0)
    .map(([k, m]) => ({ ...m, value: metricMap[k] }))

  // Evidence grouped by article_id (body field only — title is usually short)
  const evidenceByArticle: Record<string, string[]> = {}
  for (const ev of event.evidence ?? []) {
    if (!evidenceByArticle[ev.article_id]) evidenceByArticle[ev.article_id] = []
    evidenceByArticle[ev.article_id].push(ev.text)
  }

  return (
    <div className="space-y-6 max-w-5xl">
      {/* Back */}
      <button
        onClick={() => router.back()}
        className="flex items-center gap-2 text-sm text-gray-500 hover:text-gray-800 transition-colors"
      >
        ← Back to All Events
      </button>

      {/* ── Header card ── */}
      <div className="rounded-2xl border border-gray-200 bg-white shadow-sm p-6">
        <div className="flex items-start justify-between gap-4 flex-wrap">
          <div className="flex items-center gap-3">
            <div
              className="flex h-12 w-12 items-center justify-center rounded-2xl text-2xl shadow"
              style={{ background: cfg.color + '18' }}
            >
              {cfg.icon}
            </div>
            <div>
              <div className="flex items-center gap-2 flex-wrap">
                <span
                  className="rounded-full px-2.5 py-0.5 text-xs font-bold"
                  style={{ background: cfg.color + '18', color: cfg.color }}
                >
                  {cfg.label}
                </span>
                {event.subtype && (
                  <span className="rounded-full bg-gray-100 px-2.5 py-0.5 text-xs font-medium text-gray-600 capitalize">
                    {event.subtype}
                  </span>
                )}
              </div>
              <p className="mt-1 text-xs text-gray-400 font-mono">{event.incident_id}</p>
            </div>
          </div>
          <div className="text-right text-sm text-gray-500 space-y-1">
            <p>📅 {fmt(event.canonical_date)}</p>
            <p>📍 {location}</p>
            {event.member_count > 1 && <p>📰 {event.member_count} articles</p>}
            <p className="font-semibold" style={{ color: event.top_confidence >= 0.85 ? '#10B981' : '#F59E0B' }}>
              {Math.round(event.top_confidence * 100)}% confidence
            </p>
          </div>
        </div>
        {event.summary && (
          <p className="mt-4 text-gray-700 leading-relaxed border-t border-gray-100 pt-4">
            {event.summary}
          </p>
        )}
      </div>

      {/* ── Metrics ── */}
      {metricCards.length > 0 && (
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-gray-400 mb-3">Metrics</h2>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
            {metricCards.map((m) => (
              <MetricCard key={m.label} label={m.label} icon={m.icon} value={m.value} color={m.color} />
            ))}
          </div>
        </div>
      )}

      {/* ── Source Articles with collapsible full content ── */}
      {(event.members ?? []).length > 0 && (
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-gray-400 mb-3">
            Source Articles ({event.members.length}) — click ▼ to view full article with evidence highlighted
          </h2>
          <div className="space-y-3">
            {event.members.map((m, i) => (
              <ArticleCollapsible
                key={i}
                member={m}
                evidenceSentences={evidenceByArticle[m.article_id] ?? []}
              />
            ))}
          </div>
        </div>
      )}

      {/* ── Entities ── */}
      {(event.entities ?? []).length > 0 && (
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-gray-400 mb-3">
            Entities ({event.entities.length})
          </h2>
          <div className="flex flex-wrap gap-2">
            {event.entities
              .map((ent) => ({ ...ent, label: ent.entity_name || ent.name }))
              .filter((ent) => ent.label)
              .map((ent, i) => (
                <span key={i} className="rounded-full bg-gray-100 px-3 py-1 text-xs font-medium text-gray-700">
                  {ent.entity_type && <span className="text-gray-400 mr-1">{ent.entity_type}:</span>}
                  {ent.label}
                  {ent.role && <span className="text-gray-400 ml-1">({ent.role})</span>}
                </span>
              ))}
          </div>
        </div>
      )}

      {/* ── Meta footer ── */}
      <div className="rounded-xl border border-gray-100 bg-gray-50 px-5 py-4 text-xs text-gray-400 space-y-1">
        {event.extraction_model && <p>Model: {event.extraction_model}</p>}
        {(event.source_publishers ?? []).length > 0 && (
          <p>Publishers: {event.source_publishers.join(', ')}</p>
        )}
        {event.latitude != null && event.longitude != null && (
          <p>Coordinates: {event.latitude.toFixed(4)}, {event.longitude.toFixed(4)}</p>
        )}
      </div>
    </div>
  )
}
