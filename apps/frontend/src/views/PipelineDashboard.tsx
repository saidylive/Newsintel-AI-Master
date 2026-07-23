'use client'
import { useState } from 'react'
import { usePipeline } from '../hooks/usePipeline'
import Spinner from '../components/ui/Spinner'
import ErrorBox from '../components/ui/ErrorBox'
import DashboardHeader from '../components/ui/DashboardHeader'
import StatCard from '../components/ui/StatCard'
import HorizontalBarChart from '../charts/HorizontalBarChart'
import Card from '../components/ui/Card'
import BatchProgressCard from '../components/ui/BatchProgressCard'
import ConfirmModal from '../components/ui/ConfirmModal'
import { BRAND_COLOR, TYPE_CONFIG } from '../constants/theme'
import type { LLMModelInfo } from '../types'

// ── Batch size options ──────────────────────────────────────────────────────
const BATCH_OPTIONS = [10, 50, 100, 250, 500] as const
type BatchSize = (typeof BATCH_OPTIONS)[number]

// ── Provider badge colours ──────────────────────────────────────────────────
const PROVIDER_STYLES: Record<string, { bg: string; text: string; label: string }> = {
  groq:        { bg: 'bg-orange-50',  text: 'text-orange-600',  label: 'Groq' },
  openrouter:  { bg: 'bg-violet-50',  text: 'text-violet-600',  label: 'OpenRouter' },
  openai:      { bg: 'bg-green-50',   text: 'text-green-600',   label: 'OpenAI' },
  ollama:      { bg: 'bg-sky-50',     text: 'text-sky-600',     label: 'Ollama (local)' },
  fake:        { bg: 'bg-gray-100',   text: 'text-gray-500',    label: 'Fake (dev)' },
}

// ── Model info card ─────────────────────────────────────────────────────────
function ModelCard({ pass, info }: { pass: 'Pass 1' | 'Pass 2'; info: LLMModelInfo }) {
  const style = PROVIDER_STYLES[info.provider] ?? { bg: 'bg-gray-100', text: 'text-gray-600', label: info.provider }
  const isPass1 = pass === 'Pass 1'

  return (
    <div className="rounded-xl border border-gray-100 bg-white p-5 shadow-sm">
      {/* Header row */}
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-2">
          <span
            className={`rounded-md px-2.5 py-0.5 text-xs font-semibold ${
              isPass1 ? 'bg-blue-50 text-blue-600' : 'bg-purple-50 text-purple-600'
            }`}
          >
            {pass}
          </span>
          <span className="text-sm font-semibold text-gray-800">
            {isPass1 ? 'Classification' : 'Extraction'}
          </span>
        </div>
        <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${style.bg} ${style.text}`}>
          {style.label}
        </span>
      </div>

      {/* Model name */}
      <div className="mb-3">
        <p className="text-[11px] uppercase tracking-wider text-gray-400 mb-1">Model</p>
        <p className="text-sm font-mono font-medium text-gray-800 break-all">{info.model}</p>
      </div>

      {/* Role description */}
      <div className="mb-3">
        <p className="text-[11px] uppercase tracking-wider text-gray-400 mb-1">Role</p>
        <p className="text-xs text-gray-500 leading-relaxed">
          {isPass1
            ? 'Reads article headline + body, returns event type (accident / crime / disaster / crop_report) and confidence score.'
            : 'Receives pre-classified articles, extracts structured fields: location, date, casualty counts, subtype, and evidence sentences.'}
        </p>
      </div>

      {/* Ollama host (only for local) */}
      {info.host && (
        <div className="mt-3 rounded-lg bg-sky-50 px-3 py-2">
          <p className="text-[11px] uppercase tracking-wider text-sky-400 mb-0.5">Local host</p>
          <p className="text-xs font-mono text-sky-700">{info.host}</p>
        </div>
      )}
    </div>
  )
}

// ── Main page ───────────────────────────────────────────────────────────────
export default function PipelineDashboard() {
  const { status, config, loading, error, triggerBatch, triggering, cancelPipeline, cancelling, resetEvents, resetting, batchProgress, clearBatchProgress } = usePipeline()
  const [batchSize, setBatchSize] = useState<BatchSize>(100)
  const [batchError, setBatchError] = useState<string | null>(null)
  const [cancelModal, setCancelModal] = useState(false)
  const [resetModal, setResetModal] = useState(false)
  const [actionMsg, setActionMsg] = useState<string | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)

  const handleTriggerBatch = async () => {
    setBatchError(null)
    try {
      const result = await triggerBatch(batchSize)
      if (result.enqueued === 0) {
        setBatchError('No unprocessed articles found — all caught up!')
      }
    } catch (err: unknown) {
      setBatchError(err instanceof Error ? err.message : String(err))
    }
  }

  const handleConfirmCancel = async () => {
    setActionError(null)
    try {
      const result = await cancelPipeline()
      setCancelModal(false)
      setActionMsg(`✓ ${result.message}`)
      setTimeout(() => setActionMsg(null), 6000)
    } catch (err: unknown) {
      setCancelModal(false)
      setActionError(err instanceof Error ? err.message : String(err))
    }
  }

  const handleConfirmReset = async () => {
    setActionError(null)
    try {
      const result = await resetEvents()
      setResetModal(false)
      setActionMsg(`✓ ${result.message}`)
      setTimeout(() => setActionMsg(null), 6000)
    } catch (err: unknown) {
      setResetModal(false)
      setActionError(err instanceof Error ? err.message : String(err))
    }
  }

  if (loading) return <Spinner color={BRAND_COLOR} />
  if (error) return <ErrorBox message={error.message} />
  if (!status) return <ErrorBox message="No pipeline status available" />

  const unprocessed = status.articles_unqueued
  const totalHandled = status.total_articles - unprocessed
  const progressPct = status.total_articles > 0
    ? Math.round((totalHandled / status.total_articles) * 100)
    : 0

  const pipelineBreakdown = [
    { key: 'filtered',  label: 'Prefilter rejected', color: '#9CA3AF' },
    { key: 'no_event',  label: 'No event (Pass 1)',  color: '#F59E0B' },
    { key: 'done',      label: 'Events extracted',   color: '#10B981' },
    { key: 'error',     label: 'Errors',             color: '#EF4444' },
  ]

  const eventsByTypeData = Object.entries(status.events_by_type).map(([key, value]) => ({
    label: TYPE_CONFIG[key]?.label ?? key.replace('_', ' '),
    value,
  }))

  return (
    <div className="space-y-6">
      <DashboardHeader
        icon="⚡"
        title="Pipeline Status"
        subtitle="Background article processing — Pass1 → Pass2 → events"
        count={status.total_events}
        color={BRAND_COLOR}
      />

      {/* ── Cancel / Reset ── */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {/* Stop tasks */}
        <Card>
          <div className="flex flex-col gap-4">
            <div>
              <div className="flex items-center gap-2 mb-1">
                <span className="rounded-md bg-amber-50 px-2 py-0.5 text-xs font-semibold text-amber-600">Queue</span>
                <h3 className="text-sm font-semibold text-gray-800">Stop Running Tasks</h3>
              </div>
              <p className="text-xs text-gray-400 leading-relaxed">
                Revokes all pending and active Celery tasks. Already-extracted events are kept intact — only queued work is cancelled.
              </p>
            </div>
            <button
              onClick={() => setCancelModal(true)}
              disabled={cancelling}
              className="flex items-center justify-center gap-2 rounded-lg border border-amber-200 bg-amber-50 px-4 py-2 text-sm font-semibold text-amber-700 hover:bg-amber-100 disabled:opacity-50 transition-colors"
            >
              <svg className="h-4 w-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 9v6m4-6v6m7-3a9 9 0 11-18 0 9 9 0 0118 0z" />
              </svg>
              Stop Tasks
            </button>
          </div>
        </Card>

        {/* Reset events */}
        <Card>
          <div className="flex flex-col gap-4">
            <div>
              <div className="flex items-center gap-2 mb-1">
                <span className="rounded-md bg-red-50 px-2 py-0.5 text-xs font-semibold text-red-600">Destructive</span>
                <h3 className="text-sm font-semibold text-gray-800">Reset Events</h3>
              </div>
              <p className="text-xs text-gray-400 leading-relaxed">
                Permanently deletes all rows from <code className="font-mono text-gray-500">news_events</code> and related tables. Use before re-importing notebook-generated events.
              </p>
            </div>
            <button
              onClick={() => setResetModal(true)}
              disabled={resetting}
              className="flex items-center justify-center gap-2 rounded-lg border border-red-200 bg-red-50 px-4 py-2 text-sm font-semibold text-red-700 hover:bg-red-100 disabled:opacity-50 transition-colors"
            >
              <svg className="h-4 w-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
              </svg>
              Reset Events
            </button>
          </div>
        </Card>
      </div>

      {/* Shared action feedback */}
      {actionMsg && (
        <div className="flex items-center gap-2 rounded-lg border border-green-200 bg-green-50 px-4 py-3 text-sm font-medium text-green-700">
          <svg className="h-4 w-4 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
          </svg>
          {actionMsg}
        </div>
      )}
      {actionError && (
        <div className="flex items-center gap-2 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm font-medium text-red-700">
          <svg className="h-4 w-4 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
          </svg>
          {actionError}
        </div>
      )}

      {/* Confirmation modals */}
      <ConfirmModal
        open={cancelModal}
        title="Stop all running tasks?"
        description="This will revoke every pending and active Celery task. In-progress LLM calls may be interrupted. Extracted events already saved to the database will not be affected."
        confirmLabel="Yes, stop tasks"
        confirmClassName="bg-amber-500 hover:bg-amber-600 text-white"
        loading={cancelling}
        onConfirm={handleConfirmCancel}
        onCancel={() => setCancelModal(false)}
      />
      <ConfirmModal
        open={resetModal}
        title="Delete all extracted events?"
        description="This will permanently delete every row in news_events, event_entities, and event_evidence. This cannot be undone. Articles in the database are not affected."
        confirmLabel="Yes, delete all events"
        loading={resetting}
        onConfirm={handleConfirmReset}
        onCancel={() => setResetModal(false)}
      />

      {/* ── Stat cards ── */}
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
        <StatCard title="Total Articles"  value={status.total_articles}    color={BRAND_COLOR} icon="📰" subtitle="In the database" />
        <StatCard title="Pipeline Ran"    value={status.articles_logged}   color="#10B981"     icon="✅" subtitle="Ran through pipeline" />
        <StatCard title="Total Events"    value={status.total_events}      color="#8B5CF6"     icon="📊" subtitle="Extracted events" />
        <StatCard title="Awaiting"        value={unprocessed}              color="#F59E0B"     icon="⏳" subtitle="Not yet processed" />
      </div>

      {/* ── Trigger batch ── */}
      <Card>
        <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
          <div className="flex-1 min-w-0">
            <h3 className="text-sm font-semibold text-gray-800">Trigger Batch Processing</h3>
            <p className="mt-1 text-xs text-gray-400 leading-relaxed">
              Enqueue unprocessed articles into the Celery worker queue.
              Each article runs: <span className="font-medium text-gray-600">Prefilter → Pass 1 → Pass 2 → DB</span>.
            </p>

            {/* Batch size selector */}
            <div className="mt-4 flex flex-wrap items-center gap-2">
              <span className="text-xs text-gray-500 font-medium">Batch size:</span>
              {BATCH_OPTIONS.map((n) => (
                <button
                  key={n}
                  onClick={() => setBatchSize(n)}
                  className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                    batchSize === n
                      ? 'text-white shadow-sm'
                      : 'bg-gray-100 text-gray-600 hover:bg-gray-200'
                  }`}
                  style={batchSize === n ? { background: BRAND_COLOR } : {}}
                >
                  {n}
                </button>
              ))}
            </div>
          </div>

          <button
            onClick={handleTriggerBatch}
            disabled={triggering || unprocessed === 0 || (!!batchProgress && !batchProgress.done && !batchProgress.stalled)}
            className="flex shrink-0 items-center gap-2 rounded-lg px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition-opacity hover:opacity-90 disabled:opacity-50"
            style={{ background: BRAND_COLOR }}
            title={unprocessed === 0 ? 'No unprocessed articles' : `Enqueue ${batchSize} articles`}
          >
            {triggering ? (
              <>
                <svg className="h-4 w-4 animate-spin" fill="none" viewBox="0 0 24 24">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                  <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z" />
                </svg>
                Enqueuing…
              </>
            ) : (
              <>
                <span>⚡</span>
                Run {batchSize} Articles
              </>
            )}
          </button>
        </div>

        {/* Error banner */}
        {batchError && (
          <div className="mt-4 flex items-center gap-2 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm font-medium text-red-700">
            <svg className="h-4 w-4 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
            {batchError}
          </div>
        )}
      </Card>

      {/* ── Batch progress ── */}
      {batchProgress && (
        <BatchProgressCard
          progress={batchProgress}
          currentLogged={status.articles_logged}
          currentTotalEvents={status.total_events}
          onDismiss={clearBatchProgress}
        />
      )}

      {/* ── Processing progress ── */}
      <Card title="Processing Progress">
        {/* Overall bar */}
        <div className="mb-2 flex items-center justify-between text-sm">
          <span className="text-gray-600">
            <span className="font-semibold text-gray-800">{totalHandled.toLocaleString()}</span>
            {' '}of{' '}
            <span className="font-semibold text-gray-800">{status.total_articles.toLocaleString()}</span>
            {' '}articles handled
          </span>
          <span className="font-bold text-gray-800">{progressPct}%</span>
        </div>
        <div className="h-3 w-full rounded-full bg-gray-100">
          <div
            className="h-3 rounded-full transition-all duration-700"
            style={{ width: `${progressPct}%`, background: BRAND_COLOR }}
          />
        </div>
        <div className="mt-2 mb-5 flex items-center justify-between text-xs text-gray-400">
          <span>{unprocessed.toLocaleString()} articles awaiting pipeline</span>
          <span>Auto-refreshes every 10 s</span>
        </div>

        {/* Pipeline outcome breakdown */}
        {status.articles_logged > 0 && (
          <div>
            <p className="mb-3 text-xs font-medium uppercase tracking-wider text-gray-400">Pipeline outcomes</p>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              {pipelineBreakdown.map(({ key, label, color }) => {
                const count = status.by_pipeline_status[key] ?? 0
                const pct = status.articles_logged > 0
                  ? Math.round((count / status.articles_logged) * 100)
                  : 0
                return (
                  <div key={key} className="rounded-lg border border-gray-100 bg-gray-50 p-3">
                    <div className="flex items-center gap-1.5 mb-1">
                      <span className="h-2 w-2 rounded-full flex-shrink-0" style={{ background: color }} />
                      <span className="text-[10px] uppercase tracking-wider text-gray-500 truncate">{label}</span>
                    </div>
                    <p className="text-lg font-bold text-gray-800">{count.toLocaleString()}</p>
                    <div className="mt-1.5 h-1 w-full rounded-full bg-gray-200">
                      <div className="h-1 rounded-full" style={{ width: `${pct}%`, background: color }} />
                    </div>
                    <p className="mt-1 text-[10px] text-gray-400">{pct}% of ran</p>
                  </div>
                )
              })}
            </div>
          </div>
        )}
      </Card>

      {/* ── Events by type ── */}
      {eventsByTypeData.length > 0 && (
        <HorizontalBarChart data={eventsByTypeData} color={BRAND_COLOR} title="Events by Type" />
      )}

      {/* ── LLM Model details ── */}
      <div>
        <h2 className="mb-3 text-sm font-semibold text-gray-700">LLM Configuration</h2>
        {config ? (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <ModelCard pass="Pass 1" info={config.pass1} />
            <ModelCard pass="Pass 2" info={config.pass2} />
          </div>
        ) : (
          <Card>
            <p className="text-sm text-gray-400">Model configuration unavailable — backend may still be starting.</p>
          </Card>
        )}
      </div>

      {/* ── Pipeline flow ── */}
      <Card title="Pipeline Flow">
        <div className="space-y-4 text-sm text-gray-600">
          {[
            {
              badge: 'Prefilter',
              bg: 'bg-gray-100', text: 'text-gray-600',
              body: 'Keyword regex scan on title + first 800 chars of body. Articles with no matching keywords (accident / crime / disaster / crop terms) are dropped instantly — no LLM call.',
            },
            {
              badge: 'Pass 1',
              bg: 'bg-blue-50', text: 'text-blue-600',
              body: 'LLM classifies each surviving article: confirms event type and returns a confidence score. Articles labelled no_event are discarded.',
            },
            {
              badge: 'Pass 2',
              bg: 'bg-purple-50', text: 'text-purple-600',
              body: 'Type-specific extraction prompt pulls structured fields — location, date, death/injury counts, subtype, evidence sentences — and writes them to the news_events table.',
            },
            {
              badge: 'Events',
              bg: 'bg-green-50', text: 'text-green-600',
              body: 'Saved events are immediately available in the dashboards. Future runs skip already-processed articles (unprocessed_only=true).',
            },
          ].map(({ badge, bg, text, body }) => (
            <div key={badge} className="flex items-start gap-3">
              <span className={`mt-0.5 shrink-0 rounded-md px-2 py-0.5 text-xs font-semibold ${bg} ${text}`}>
                {badge}
              </span>
              <p className="leading-relaxed">{body}</p>
            </div>
          ))}
        </div>
      </Card>
    </div>
  )
}
