import type { NewsEvent, EventMetric } from '../types'

export function filterByType(events: NewsEvent[], type: string): NewsEvent[] {
  return events.filter((e) => e.event_type === type)
}

export function groupByMonth(
  events: NewsEvent[]
): { month: string; count: number }[] {
  const counts: Record<string, number> = {}
  events.forEach((e) => {
    if (!e.canonical_date) return
    const month = String(e.canonical_date).slice(0, 7)
    counts[month] = (counts[month] ?? 0) + 1
  })
  return Object.entries(counts)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([month, count]) => ({ month, count }))
}

export function groupByDistrict(
  events: NewsEvent[],
  topN = 10
): { district: string; count: number }[] {
  const counts: Record<string, number> = {}
  events.forEach((e) => {
    const k = e.district || 'Unknown'
    counts[k] = (counts[k] ?? 0) + 1
  })
  return Object.entries(counts)
    .sort(([, a], [, b]) => b - a)
    .slice(0, topN)
    .map(([district, count]) => ({ district, count }))
}

export function groupByDivision(
  events: NewsEvent[]
): { division: string; count: number }[] {
  const counts: Record<string, number> = {}
  events.forEach((e) => {
    const k = (e.division || 'Unknown').replace(' Division', '')
    counts[k] = (counts[k] ?? 0) + 1
  })
  return Object.entries(counts)
    .sort(([, a], [, b]) => b - a)
    .map(([division, count]) => ({ division, count }))
}

export function groupBySubtype(
  events: NewsEvent[]
): { name: string; value: number }[] {
  const counts: Record<string, number> = {}
  events.forEach((e) => {
    const k = e.subtype || 'other'
    counts[k] = (counts[k] ?? 0) + 1
  })
  return Object.entries(counts)
    .sort(([, a], [, b]) => b - a)
    .map(([name, value]) => ({ name, value }))
}

// Per-incident plausibility ceilings for casualty counts. A value above these
// is almost certainly a number-extraction error — a monetary or population
// figure the model mislabelled as a casualty count (the corpus contains real
// examples: "1,000,000 deaths" from a single local road accident). A single
// Bangladeshi local-news incident does not exceed these, so such values are
// excluded from headline totals rather than allowed to dominate them.
//
// Effect on the corpus: this drops ~2% of death_count rows but brings the sum
// from an absurd 3.37M to a realistic ~39k; the median (2) is unchanged. It is
// a display-layer guard against known pipeline noise — see
// docs/models/evaluation-status.md (only ~2% of numbers are located back in the
// article body, so the number channel is the least reliable one).
const PLAUSIBLE_MAX: Record<string, number> = {
  death_count: 1000,
  injury_count: 1000,
  arrested_count: 1000,
  victim_count: 1000,
  missing_count: 1000,
  suspect_count: 1000,
}

/** Total metric values across the given events, excluding implausible outliers. */
export function sumMetric(
  events: NewsEvent[],
  metrics: EventMetric[],
  metricName: string
): number {
  return sumMetricGuarded(events, metrics, metricName).total
}

/** Like sumMetric, but also reports how many outlier values were excluded so
 *  the UI can disclose the guard instead of hiding it. */
export function sumMetricGuarded(
  events: NewsEvent[],
  metrics: EventMetric[],
  metricName: string
): { total: number; excluded: number } {
  const ids = new Set(events.map((e) => e.incident_id))
  const cap = PLAUSIBLE_MAX[metricName] ?? Infinity
  let total = 0
  let excluded = 0
  for (const m of metrics) {
    if (!ids.has(m.incident_id) || m.metric_name !== metricName) continue
    const v = Number(m.value) || 0
    if (v > cap) excluded += 1
    else total += v
  }
  return { total, excluded }
}

export function metricByDistrict(
  events: NewsEvent[],
  metrics: EventMetric[],
  metricName: string,
  topN = 8
): { district: string; value: number }[] {
  const idToDistrict: Record<string, string> = {}
  events.forEach((e) => {
    idToDistrict[e.incident_id] = e.district || 'Unknown'
  })
  const byDistrict: Record<string, number> = {}
  metrics
    .filter((m) => m.metric_name === metricName && idToDistrict[m.incident_id])
    .forEach((m) => {
      const d = idToDistrict[m.incident_id]
      byDistrict[d] = (byDistrict[d] ?? 0) + (Number(m.value) || 0)
    })
  return Object.entries(byDistrict)
    .sort(([, a], [, b]) => b - a)
    .slice(0, topN)
    .map(([district, value]) => ({ district, value }))
}

export function metricByMonth(
  events: NewsEvent[],
  metrics: EventMetric[],
  metricName: string
): { month: string; value: number }[] {
  const idToMonth: Record<string, string> = {}
  events.forEach((e) => {
    if (e.canonical_date) {
      idToMonth[e.incident_id] = String(e.canonical_date).slice(0, 7)
    }
  })
  const byMonth: Record<string, number> = {}
  metrics
    .filter((m) => m.metric_name === metricName && idToMonth[m.incident_id])
    .forEach((m) => {
      const mo = idToMonth[m.incident_id]
      byMonth[mo] = (byMonth[mo] ?? 0) + (Number(m.value) || 0)
    })
  return Object.entries(byMonth)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([month, value]) => ({ month, value }))
}
