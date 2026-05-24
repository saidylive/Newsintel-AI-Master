export function filterByType(events, type) {
  return events.filter(e => e.event_type === type)
}

export function groupByMonth(events) {
  const counts = {}
  events.forEach(e => {
    if (!e.canonical_date) return
    const month = String(e.canonical_date).slice(0, 7)
    counts[month] = (counts[month] || 0) + 1
  })
  return Object.entries(counts)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([month, count]) => ({ month, count }))
}

export function groupByDistrict(events, topN = 10) {
  const counts = {}
  events.forEach(e => {
    const k = e.district || 'Unknown'
    counts[k] = (counts[k] || 0) + 1
  })
  return Object.entries(counts)
    .sort(([, a], [, b]) => b - a)
    .slice(0, topN)
    .map(([district, count]) => ({ district, count }))
}

export function groupByDivision(events) {
  const counts = {}
  events.forEach(e => {
    const k = (e.division || 'Unknown').replace(' Division', '')
    counts[k] = (counts[k] || 0) + 1
  })
  return Object.entries(counts)
    .sort(([, a], [, b]) => b - a)
    .map(([division, count]) => ({ division, count }))
}

export function groupBySubtype(events) {
  const counts = {}
  events.forEach(e => {
    const k = e.subtype || 'other'
    counts[k] = (counts[k] || 0) + 1
  })
  return Object.entries(counts)
    .sort(([, a], [, b]) => b - a)
    .map(([name, value]) => ({ name, value }))
}

export function sumMetric(events, metrics, metricName) {
  const ids = new Set(events.map(e => e.incident_id))
  return metrics
    .filter(m => ids.has(m.incident_id) && m.metric_name === metricName)
    .reduce((s, m) => s + (Number(m.value) || 0), 0)
}

export function metricByDistrict(events, metrics, metricName, topN = 8) {
  const idToDistrict = {}
  events.forEach(e => { idToDistrict[e.incident_id] = e.district || 'Unknown' })
  const byDistrict = {}
  metrics
    .filter(m => m.metric_name === metricName && idToDistrict[m.incident_id])
    .forEach(m => {
      const d = idToDistrict[m.incident_id]
      byDistrict[d] = (byDistrict[d] || 0) + (Number(m.value) || 0)
    })
  return Object.entries(byDistrict)
    .sort(([, a], [, b]) => b - a)
    .slice(0, topN)
    .map(([district, value]) => ({ district, value }))
}

export function metricByMonth(events, metrics, metricName) {
  const idToMonth = {}
  events.forEach(e => {
    if (e.canonical_date) {
      idToMonth[e.incident_id] = String(e.canonical_date).slice(0, 7)
    }
  })
  const byMonth = {}
  metrics
    .filter(m => m.metric_name === metricName && idToMonth[m.incident_id])
    .forEach(m => {
      const mo = idToMonth[m.incident_id]
      byMonth[mo] = (byMonth[mo] || 0) + (Number(m.value) || 0)
    })
  return Object.entries(byMonth)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([month, value]) => ({ month, value }))
}
