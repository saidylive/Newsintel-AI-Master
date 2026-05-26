'use client'
import { useEffect, useState } from 'react'
import type { BatchProgress } from '../../hooks/usePipeline'
import { BRAND_COLOR } from '../../constants/theme'

interface Props {
  progress: BatchProgress
  currentLogged: number
  currentTotalEvents: number
  onDismiss: () => void
}

function useElapsed(startedAt: number, stopped: boolean) {
  const [elapsed, setElapsed] = useState(Math.floor((Date.now() - startedAt) / 1000))
  useEffect(() => {
    if (stopped) return
    const id = setInterval(() => setElapsed(Math.floor((Date.now() - startedAt) / 1000)), 1000)
    return () => clearInterval(id)
  }, [startedAt, stopped])
  return elapsed
}

function fmtElapsed(s: number) {
  if (s < 60) return `${s}s`
  return `${Math.floor(s / 60)}m ${s % 60}s`
}

export default function BatchProgressCard({ progress, currentLogged, currentTotalEvents, onDismiss }: Props) {
  const elapsed = useElapsed(progress.startedAt, progress.done || progress.stalled)

  // articles_logged is the reliable completion counter — every article gets a log entry
  const logsAdded = Math.min(progress.enqueued, currentLogged - progress.baselineLogged)
  const newEvents = currentTotalEvents - progress.baselineEvents
  const pct = progress.enqueued > 0 ? Math.round((logsAdded / progress.enqueued) * 100) : 0
  const rate = elapsed > 0 ? (logsAdded / elapsed).toFixed(2) : '—'
  const remaining =
    !progress.done && !progress.stalled && logsAdded > 0 && elapsed > 0
      ? Math.round((progress.enqueued - logsAdded) / (logsAdded / elapsed))
      : null

  const isDone = progress.done || pct >= 100
  const isIdle = isDone || progress.stalled

  return (
    <div className={`rounded-xl border p-5 shadow-sm ${isDone ? 'border-green-100 bg-green-50' : 'border-blue-100 bg-blue-50'}`}>
      {/* Header */}
      <div className="mb-4 flex items-center justify-between">
        <div className="flex items-center gap-2">
          {isIdle ? (
            <span className={`h-2 w-2 rounded-full ${isDone ? 'bg-green-500' : 'bg-gray-400'}`} />
          ) : (
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-blue-400 opacity-75" />
              <span className="relative inline-flex h-2 w-2 rounded-full bg-blue-500" />
            </span>
          )}
          <span className="text-sm font-semibold text-gray-800">
            {isDone ? 'Batch complete' : progress.stalled ? 'Stalled — no progress' : 'Batch running…'}
          </span>
        </div>
        <button
          onClick={onDismiss}
          className={`rounded-md p-1 text-gray-400 hover:text-gray-600 ${isDone ? 'hover:bg-green-100' : 'hover:bg-blue-100'}`}
          title="Dismiss"
        >
          <svg className="h-4 w-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
          </svg>
        </button>
      </div>

      {/* Progress bar */}
      <div className="mb-2 flex items-center justify-between text-xs text-gray-500">
        <span>
          <span className="font-semibold text-gray-800">{logsAdded.toLocaleString()}</span>
          {' '}of{' '}
          <span className="font-semibold text-gray-800">{progress.enqueued.toLocaleString()}</span>
          {' '}articles processed
        </span>
        <span className="font-bold text-gray-700">{pct}%</span>
      </div>
      <div className={`h-2.5 w-full rounded-full ${isDone ? 'bg-green-100' : 'bg-blue-100'}`}>
        <div
          className="h-2.5 rounded-full transition-all duration-700"
          style={{ width: `${pct}%`, background: isDone ? '#10B981' : BRAND_COLOR }}
        />
      </div>

      {/* Stats */}
      <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
        <Stat label="Requested"  value={progress.enqueued.toLocaleString()} />
        <Stat label="Processed"  value={logsAdded.toLocaleString()} highlight={!isDone} />
        <Stat label="New events" value={`+${newEvents.toLocaleString()}`} />
        <Stat
          label={isDone ? 'Elapsed' : remaining !== null ? 'Est. remaining' : 'Elapsed'}
          value={isDone || remaining === null ? fmtElapsed(elapsed) : fmtElapsed(remaining)}
        />
      </div>

      {progress.stalled && !isDone && (
        <p className="mt-3 text-xs text-gray-400">
          No progress detected for 45 s. Articles filtered before LLM calls do not update the events counter.
        </p>
      )}
    </div>
  )
}

function Stat({ label, value, highlight }: { label: string; value: string; highlight?: boolean }) {
  return (
    <div className="rounded-lg bg-white px-3 py-2 shadow-sm">
      <p className="text-[10px] uppercase tracking-wider text-gray-400">{label}</p>
      <p className={`text-sm font-semibold ${highlight ? 'text-blue-600' : 'text-gray-800'}`}>{value}</p>
    </div>
  )
}
