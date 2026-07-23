'use client'
import { useAudit } from '../hooks/useAudit'
import Spinner from '../components/ui/Spinner'
import ErrorBox from '../components/ui/ErrorBox'
import type { AuditData, FunnelStage } from '../types'

// ── Helpers ────────────────────────────────────────────────────────────────
function fmt(n: number | null | undefined): string {
  if (n == null) return '—'
  return n.toLocaleString()
}

function pct(part: number, total: number): string {
  if (!total) return '—'
  return ((part / total) * 100).toFixed(1) + '%'
}

function dropPct(current: number | null, prev: number | null): string {
  if (current == null || prev == null || !prev) return ''
  const d = ((prev - current) / prev) * 100
  return d > 0 ? `▼ ${d.toFixed(1)}%` : ''
}

const TYPE_COLORS: Record<string, string> = {
  accident:    '#F59E0B',
  disaster:    '#3B82F6',
  crime:       '#EF4444',
  crop_report: '#10B981',
}

const STAGE_ICONS: Record<string, string> = {
  raw:         '🗄️',
  cleaned:     '🧹',
  prefiltered: '🔎',
  pass1_total: '🤖',
  pass1_events:'✅',
  pass2:       '📋',
  verified:    '🔬',
  final:       '🏁',
}

// ── Sub-components ─────────────────────────────────────────────────────────

function SectionTitle({ children }: { children: React.ReactNode }) {
  return (
    <h2 className="mb-4 text-base font-semibold uppercase tracking-wide text-gray-700">
      {children}
    </h2>
  )
}

function AuditCard({ children, className = '' }: { children: React.ReactNode; className?: string }) {
  return (
    <div className={`rounded-2xl border border-gray-200 bg-white p-5 ${className}`}>
      {children}
    </div>
  )
}

function FunnelView({ funnel }: { funnel: FunnelStage[] }) {
  return (
    <AuditCard>
      <SectionTitle>Pipeline Funnel</SectionTitle>
      <div className="flex flex-col gap-0">
        {funnel.map((stage, i) => {
          const prev = i > 0 ? funnel[i - 1].count : null
          const count = stage.count
          const maxCount = funnel[0].count || 1
          const width = count != null ? Math.max(4, (count / maxCount) * 100) : 0
          const drop = dropPct(count, prev)
          return (
            <div key={stage.stage}>
              <div className="flex items-center gap-3 py-2">
                <span className="w-6 text-center text-base">
                  {STAGE_ICONS[stage.stage] || '→'}
                </span>
                <div className="flex-1">
                  <div className="mb-1 flex items-center justify-between">
                    <span className="text-sm font-medium text-gray-700">{stage.label}</span>
                    <div className="flex items-center gap-3">
                      {drop && (
                        <span className="text-xs font-medium text-red-400">{drop}</span>
                      )}
                      <span className="text-sm font-bold tabular-nums text-gray-800">
                        {fmt(count)}
                      </span>
                    </div>
                  </div>
                  <div className="h-2 w-full rounded-full bg-gray-100">
                    <div
                      className="h-2 rounded-full transition-all duration-500"
                      style={{
                        width: `${width}%`,
                        background: i === 0 ? '#6B7280' : i < 3 ? '#3B82F6' : '#10B981',
                        opacity: 0.7 + (i / funnel.length) * 0.3,
                      }}
                    />
                  </div>
                </div>
              </div>
              {i < funnel.length - 1 && (
                <div className="ml-9 h-4 w-0.5 bg-gray-200" />
              )}
            </div>
          )
        })}
      </div>
    </AuditCard>
  )
}

function LanguageBreakdown({ lang }: { lang: Record<string, number> }) {
  const total = Object.values(lang).reduce((a, b) => a + b, 0)
  const entries = Object.entries(lang).sort((a, b) => b[1] - a[1])
  const colors: Record<string, string> = { bn: '#8B5CF6', en: '#3B82F6' }
  return (
    <AuditCard>
      <SectionTitle>Language Breakdown</SectionTitle>
      <div className="space-y-3">
        {entries.map(([lg, count]) => (
          <div key={lg}>
            <div className="mb-1 flex justify-between text-sm">
              <span className="font-medium uppercase text-gray-700">{lg}</span>
              <span className="tabular-nums text-gray-500">
                {fmt(count)} <span className="text-gray-400">({pct(count, total)})</span>
              </span>
            </div>
            <div className="h-2 w-full rounded-full bg-gray-100">
              <div
                className="h-2 rounded-full"
                style={{ width: pct(count, total), background: colors[lg] || '#6B7280' }}
              />
            </div>
          </div>
        ))}
      </div>
    </AuditCard>
  )
}

function SourceTable({ sources }: { sources: { source: string; count: number }[] }) {
  const total = sources.reduce((a, s) => a + s.count, 0)
  return (
    <AuditCard>
      <SectionTitle>Top Sources (cleaned articles)</SectionTitle>
      <div className="overflow-hidden">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-gray-100">
              <th className="pb-2 text-left font-medium text-gray-500">Source</th>
              <th className="pb-2 text-right font-medium text-gray-500">Articles</th>
              <th className="pb-2 text-right font-medium text-gray-500">Share</th>
            </tr>
          </thead>
          <tbody>
            {sources.map((s) => (
              <tr key={s.source} className="border-b border-gray-50">
                <td className="py-1.5 text-gray-700">{s.source}</td>
                <td className="py-1.5 text-right tabular-nums text-gray-800">{fmt(s.count)}</td>
                <td className="py-1.5 text-right tabular-nums text-gray-400">
                  {pct(s.count, total)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </AuditCard>
  )
}

function PrefilterStats({ pf }: { pf: AuditData['prefilter'] }) {
  const types = ['accident', 'disaster', 'crop_report', 'crime']
  return (
    <AuditCard>
      <SectionTitle>Prefilter Signal Breakdown</SectionTitle>
      <div className="mb-5 grid grid-cols-2 gap-4">
        <div className="rounded-xl bg-gray-50 p-3 text-center">
          <div className="text-xl font-bold text-gray-800">{fmt(pf.kept_rows)}</div>
          <div className="mt-0.5 text-xs text-gray-500">
            Kept ({pct(pf.kept_rows, pf.input_rows)})
          </div>
        </div>
        <div className="rounded-xl bg-gray-50 p-3 text-center">
          <div className="text-xl font-bold text-gray-800">{fmt(pf.dropped_rows)}</div>
          <div className="mt-0.5 text-xs text-gray-500">
            Dropped ({pct(pf.dropped_rows, pf.input_rows)})
          </div>
        </div>
        <div className="rounded-xl bg-gray-50 p-3 text-center">
          <div className="text-xl font-bold text-amber-600">{fmt(pf.kept_by_keyword_only)}</div>
          <div className="mt-0.5 text-xs text-gray-500">Keyword-only</div>
        </div>
        <div className="rounded-xl bg-gray-50 p-3 text-center">
          <div className="text-xl font-bold text-purple-600">{fmt(pf.kept_by_embedding_only)}</div>
          <div className="mt-0.5 text-xs text-gray-500">Embedding-only</div>
        </div>
      </div>
      <div className="mb-3 text-xs text-gray-400">
        Thresholds — en: {pf.cosine_threshold} · bn: {pf.cosine_threshold_bn}
      </div>
      <div className="space-y-2">
        {types.map((t) => {
          const kw = pf.per_type_keyword_hits?.[t] || 0
          const emb = pf.per_type_embedding_hits?.[t] || 0
          const color = TYPE_COLORS[t] || '#6B7280'
          return (
            <div key={t} className="flex items-center gap-3">
              <div className="h-2 w-2 flex-shrink-0 rounded-full" style={{ background: color }} />
              <span className="w-24 text-xs capitalize text-gray-600">
                {t.replace('_', ' ')}
              </span>
              <span className="w-16 text-xs tabular-nums text-amber-600">{fmt(kw)} kw</span>
              <span className="text-xs tabular-nums text-purple-500">{fmt(emb)} emb</span>
            </div>
          )
        })}
      </div>
    </AuditCard>
  )
}

function Pass1Stats({ p1 }: { p1: AuditData['pass1'] }) {
  const byType = p1.by_type || {}
  return (
    <AuditCard>
      <SectionTitle>Pass 1 — Classification</SectionTitle>
      <div className="mb-4 grid grid-cols-3 gap-3">
        <div className="rounded-xl bg-gray-50 p-3 text-center">
          <div className="text-lg font-bold text-gray-800">{fmt(p1.total_classified)}</div>
          <div className="text-xs text-gray-500">Classified</div>
        </div>
        <div className="rounded-xl bg-gray-50 p-3 text-center">
          <div className="text-lg font-bold text-green-600">{fmt(p1.has_event)}</div>
          <div className="text-xs text-gray-500">Has Event</div>
        </div>
        <div className="rounded-xl bg-gray-50 p-3 text-center">
          <div className="text-lg font-bold text-gray-400">{fmt(p1.no_event)}</div>
          <div className="text-xs text-gray-500">No Event</div>
        </div>
      </div>
      <div className="space-y-2">
        {Object.entries(byType).map(([t, c]) => (
          <div key={t} className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div
                className="h-2 w-2 rounded-full"
                style={{ background: TYPE_COLORS[t] || '#6B7280' }}
              />
              <span className="text-sm capitalize text-gray-600">{t.replace('_', ' ')}</span>
            </div>
            <span className="text-sm font-semibold tabular-nums text-gray-800">
              {fmt(c as number)}
            </span>
          </div>
        ))}
      </div>
      <p className="mt-3 text-xs italic text-gray-400">
        Note: Pass 1 is still running — {fmt(p1.total_classified)} of 46,110 classified so far.
      </p>
    </AuditCard>
  )
}

function Pass2Stats({ p2 }: { p2: Record<string, number> }) {
  const total = Object.values(p2).reduce((a, b) => a + b, 0)
  return (
    <AuditCard>
      <SectionTitle>Pass 2 — Extraction</SectionTitle>
      <div className="mb-3 text-2xl font-bold text-gray-800">
        {fmt(total)} <span className="text-sm font-normal text-gray-400">events extracted</span>
      </div>
      <div className="space-y-2">
        {Object.entries(p2).map(([t, c]) => (
          <div key={t} className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div
                className="h-2 w-2 rounded-full"
                style={{ background: TYPE_COLORS[t] || '#6B7280' }}
              />
              <span className="text-sm capitalize text-gray-600">{t.replace('_', ' ')}</span>
            </div>
            <span className="text-sm font-semibold tabular-nums text-gray-800">{fmt(c)}</span>
          </div>
        ))}
      </div>
    </AuditCard>
  )
}

function FinalStats({ byType }: { byType: Record<string, number> }) {
  const total = Object.values(byType).reduce((a, b) => a + b, 0)
  return (
    <AuditCard>
      <SectionTitle>Final Incidents</SectionTitle>
      <div className="mb-3 text-2xl font-bold text-gray-800">
        {fmt(total)} <span className="text-sm font-normal text-gray-400">promoted incidents</span>
      </div>
      <div className="space-y-2">
        {Object.entries(byType).map(([t, c]) => (
          <div key={t} className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div
                className="h-2 w-2 rounded-full"
                style={{ background: TYPE_COLORS[t] || '#6B7280' }}
              />
              <span className="text-sm capitalize text-gray-600">{t.replace('_', ' ')}</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="text-xs text-gray-400">{pct(c as number, total)}</span>
              <span className="text-sm font-semibold tabular-nums text-gray-800">
                {fmt(c as number)}
              </span>
            </div>
          </div>
        ))}
      </div>
    </AuditCard>
  )
}

function LLMCostCard({ cost }: { cost: AuditData['llm_cost'] }) {
  const passOrder = [
    'pass1', 'pass1_fallback', 'pass2_accident', 'pass2_disaster',
    'pass2_crime', 'pass2_crop_report',
  ]
  const sortedPasses = [
    ...passOrder.filter((p) => cost.by_pass[p]),
    ...Object.keys(cost.by_pass).filter((p) => !passOrder.includes(p)),
  ]

  return (
    <AuditCard>
      <SectionTitle>LLM Cost Summary</SectionTitle>
      <div className="mb-4 grid grid-cols-3 gap-3">
        <div className="rounded-xl bg-gray-50 p-3 text-center">
          <div className="text-lg font-bold text-gray-800">${cost.total_cost_usd.toFixed(4)}</div>
          <div className="text-xs text-gray-500">Total Cost</div>
        </div>
        <div className="rounded-xl bg-gray-50 p-3 text-center">
          <div className="text-lg font-bold text-gray-800">{fmt(cost.total_calls)}</div>
          <div className="text-xs text-gray-500">API Calls</div>
        </div>
        <div className="rounded-xl bg-gray-50 p-3 text-center">
          <div className="text-lg font-bold text-gray-800">
            {(cost.total_tokens / 1_000_000).toFixed(2)}M
          </div>
          <div className="text-xs text-gray-500">Tokens</div>
        </div>
      </div>
      <div className="overflow-hidden">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-gray-100">
              <th className="pb-2 text-left font-medium text-gray-500">Pass</th>
              <th className="pb-2 text-right font-medium text-gray-500">Calls</th>
              <th className="pb-2 text-right font-medium text-gray-500">Tokens</th>
              <th className="pb-2 text-right font-medium text-gray-500">Cost</th>
            </tr>
          </thead>
          <tbody>
            {sortedPasses.map((p) => {
              const s = cost.by_pass[p]
              return (
                <tr key={p} className="border-b border-gray-50">
                  <td className="py-1.5 text-gray-600">{p}</td>
                  <td className="py-1.5 text-right tabular-nums text-gray-700">{fmt(s.calls)}</td>
                  <td className="py-1.5 text-right tabular-nums text-gray-700">
                    {(s.tokens / 1000).toFixed(1)}K
                  </td>
                  <td className="py-1.5 text-right tabular-nums text-gray-700">
                    ${s.cost_usd.toFixed(4)}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </AuditCard>
  )
}

// ── Main Page ──────────────────────────────────────────────────────────────
export default function PipelineAudit() {
  const { data, loading, error } = useAudit()

  if (loading) return <Spinner />
  if (error || !data) return <ErrorBox message={error?.message || 'No data'} />

  const totalCleaned = data.funnel.find((s) => s.stage === 'cleaned')?.count ?? 0

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="h-12 w-1 flex-shrink-0 rounded-full bg-gradient-to-b from-blue-500 to-green-500" />
        <div>
          <div className="flex items-center gap-2">
            <span className="text-2xl">🔭</span>
            <h1 className="text-2xl font-bold text-gray-800">Pipeline Audit</h1>
          </div>
          <p className="mt-0.5 text-sm text-gray-500">
            End-to-end data flow: raw crawl → final incidents
          </p>
        </div>
      </div>

      {/* Top row: funnel + language + sources */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <div className="lg:col-span-1">
          <FunnelView funnel={data.funnel} />
        </div>
        <div className="lg:col-span-2 grid grid-cols-1 content-start gap-5 sm:grid-cols-2">
          <LanguageBreakdown lang={data.language_breakdown} />
          <SourceTable sources={data.source_breakdown} />
        </div>
      </div>

      {/* Middle row: prefilter + pass1 + pass2 + final */}
      <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 xl:grid-cols-4">
        <PrefilterStats pf={data.prefilter} />
        <Pass1Stats p1={data.pass1} />
        <Pass2Stats p2={data.pass2} />
        <FinalStats byType={data.final_by_type} />
      </div>

      {/* Bottom: LLM cost */}
      <LLMCostCard cost={data.llm_cost} />

      {/* Suppress unused warning */}
      {totalCleaned !== undefined && null}
    </div>
  )
}
