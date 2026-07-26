'use client'
import { useState, useEffect } from 'react'
import type { NewsEvent, EventMetric } from '../types'

export interface EventsState {
  events: NewsEvent[]
  metrics: EventMetric[]
  loading: boolean
  error: Error | null
}

/** Shape returned by the DB-backed `/events` endpoint (NewsEventRead). */
interface DbEvent {
  incident_id: string | null
  event_type: string
  event_subtype: string | null
  event_date: string | null
  district: string | null
  division: string | null
  country: string | null
  summary: string | null
  member_count: number | null
  confidence: number | string | null
  latitude: number | string | null
  longitude: number | string | null
  metrics: Array<{ metric_name: string; value: number; published_at: string | null }> | null
}

const num = (v: number | string | null): number | null =>
  v === null || v === '' ? null : Number(v)

/**
 * Events + numeric metrics, sourced from Postgres via `/events`. The promotion
 * payload was imported into `news_events` (one row per incident), so this maps
 * the DB shape back to the incident-oriented view model the dashboards expect,
 * and flattens each row's `metrics` JSONB into the flat `EventMetric[]` list.
 */
export function useEvents(): EventsState {
  const [events, setEvents] = useState<NewsEvent[]>([])
  const [metrics, setMetrics] = useState<EventMetric[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<Error | null>(null)

  useEffect(() => {
    fetch('/api/events?limit=10000')
      .then((r) => {
        if (!r.ok) throw new Error(`Events fetch failed: ${r.status}`)
        return r.json() as Promise<DbEvent[]>
      })
      .then((rows) => {
        const evts: NewsEvent[] = rows.map((e) => ({
          incident_id: e.incident_id ?? String(e.event_type),
          event_type: e.event_type as NewsEvent['event_type'],
          subtype: e.event_subtype ?? '',
          canonical_date: e.event_date,
          district: e.district ?? '',
          division: e.division ?? '',
          country: e.country ?? '',
          summary: e.summary ?? '',
          member_count: e.member_count ?? 1,
          top_confidence: num(e.confidence) ?? 0,
          latitude: num(e.latitude),
          longitude: num(e.longitude),
        }))

        const mets: EventMetric[] = []
        for (const e of rows) {
          if (!e.incident_id || !e.metrics) continue
          for (const m of e.metrics) {
            mets.push({
              incident_id: e.incident_id,
              event_type: e.event_type,
              metric_name: m.metric_name,
              value: m.value,
              published_at: m.published_at,
            })
          }
        }

        setEvents(evts)
        setMetrics(mets)
      })
      .catch((err: unknown) =>
        setError(err instanceof Error ? err : new Error(String(err)))
      )
      .finally(() => setLoading(false))
  }, [])

  return { events, metrics, loading, error }
}
