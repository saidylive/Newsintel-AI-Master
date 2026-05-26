'use client'
import { useState, useEffect, useRef, useCallback } from 'react'
import type { PipelineStatus, PipelineConfig, BatchEnqueueResponse } from '../types'

export interface CancelResponse {
  tasks_purged: number
  message: string
}

export interface ResetResponse {
  events_deleted: number
  message: string
}

export interface BatchProgress {
  enqueued: number
  baselineLogged: number    // articles_logged when batch triggered
  baselineEvents: number    // total_events when batch triggered
  startedAt: number
  lastChangeAt: number
  done: boolean             // logsAdded >= enqueued
  stalled: boolean          // no movement for STALL_MS (fallback)
}

export interface PipelineState {
  status: PipelineStatus | null
  config: PipelineConfig | null
  loading: boolean
  error: Error | null
  triggerBatch: (limit?: number) => Promise<BatchEnqueueResponse>
  triggering: boolean
  cancelPipeline: () => Promise<CancelResponse>
  cancelling: boolean
  resetEvents: () => Promise<ResetResponse>
  resetting: boolean
  batchProgress: BatchProgress | null
  clearBatchProgress: () => void
}

const FAST_MS = 2_000
const SLOW_MS = 10_000
const STALL_MS = 45_000

export function usePipeline(): PipelineState {
  const [status, setStatus] = useState<PipelineStatus | null>(null)
  const [config, setConfig] = useState<PipelineConfig | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<Error | null>(null)
  const [triggering, setTriggering] = useState(false)
  const [cancelling, setCancelling] = useState(false)
  const [resetting, setResetting] = useState(false)
  const [batchProgress, setBatchProgress] = useState<BatchProgress | null>(null)

  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const progressRef = useRef<BatchProgress | null>(null)
  progressRef.current = batchProgress

  const setInterval_ = useCallback((ms: number) => {
    if (intervalRef.current) clearInterval(intervalRef.current)
    intervalRef.current = setInterval(poll, ms) // eslint-disable-line @typescript-eslint/no-use-before-define
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const poll = useCallback(() => {
    fetch('/pipeline/status')
      .then((r) => {
        if (!r.ok) throw new Error(`Pipeline status fetch failed: ${r.status}`)
        return r.json() as Promise<PipelineStatus>
      })
      .then((data) => {
        setStatus(data)
        setError(null)

        const prog = progressRef.current
        if (!prog) return

        const now = Date.now()
        // Use articles_logged as the primary completion signal —
        // every article gets a log entry (filtered/no_event/done/error).
        const logsAdded = data.articles_logged - prog.baselineLogged
        const eventsAdded = data.total_events - prog.baselineEvents
        const anyMoved = logsAdded > 0 || eventsAdded > 0
        const newLastChange = anyMoved ? now : prog.lastChangeAt
        const done = logsAdded >= prog.enqueued
        const stalled = !done && (now - newLastChange > STALL_MS)

        setBatchProgress((p) =>
          p ? { ...p, lastChangeAt: newLastChange, done, stalled } : null
        )

        if (done || stalled) setInterval_(SLOW_MS)
      })
      .catch((err: unknown) => setError(err instanceof Error ? err : new Error(String(err))))
      .finally(() => setLoading(false))
  }, [setInterval_])

  const fetchConfig = useCallback(() => {
    fetch('/pipeline/config')
      .then((r) => (r.ok ? r.json() as Promise<PipelineConfig> : null))
      .then((data) => { if (data) setConfig(data) })
      .catch(() => {})
  }, [])

  useEffect(() => {
    poll()
    fetchConfig()
    intervalRef.current = setInterval(poll, SLOW_MS)
    return () => { if (intervalRef.current) clearInterval(intervalRef.current) }
  }, [poll, fetchConfig])

  const triggerBatch = async (limit = 100): Promise<BatchEnqueueResponse> => {
    setTriggering(true)
    try {
      // Snapshot BEFORE triggering — Celery workers can log articles within
      // milliseconds of dispatch, so a post-trigger snapshot would already
      // include completed articles and make the baseline too high.
      const preSnap = await fetch('/pipeline/status').then((s) => s.json() as Promise<PipelineStatus>)

      const r = await fetch(`/pipeline/process_batch?limit=${limit}`, { method: 'POST' })
      if (!r.ok) {
        const body = await r.text()
        throw new Error(body || `Batch trigger failed: ${r.status}`)
      }
      const data = (await r.json()) as BatchEnqueueResponse

      setStatus(preSnap)

      if (data.enqueued > 0) {
        const now = Date.now()
        setBatchProgress({
          enqueued: data.enqueued,
          baselineLogged: preSnap.articles_logged,
          baselineEvents: preSnap.total_events,
          startedAt: now,
          lastChangeAt: now,
          done: false,
          stalled: false,
        })
        setInterval_(FAST_MS)
      }
      return data
    } finally {
      setTriggering(false)
    }
  }

  const cancelPipeline = async (): Promise<CancelResponse> => {
    setCancelling(true)
    try {
      const r = await fetch('/pipeline/cancel', { method: 'POST' })
      if (!r.ok) throw new Error((await r.text()) || `Cancel failed: ${r.status}`)
      return (await r.json()) as CancelResponse
    } finally {
      setCancelling(false)
    }
  }

  const resetEvents = async (): Promise<ResetResponse> => {
    setResetting(true)
    try {
      const r = await fetch('/pipeline/reset', { method: 'POST' })
      if (!r.ok) throw new Error((await r.text()) || `Reset failed: ${r.status}`)
      const data = (await r.json()) as ResetResponse
      setBatchProgress(null)
      setInterval_(SLOW_MS)
      poll()
      return data
    } finally {
      setResetting(false)
    }
  }

  const clearBatchProgress = () => {
    setBatchProgress(null)
    setInterval_(SLOW_MS)
  }

  return {
    status, config, loading, error,
    triggerBatch, triggering,
    cancelPipeline, cancelling,
    resetEvents, resetting,
    batchProgress, clearBatchProgress,
  }
}
