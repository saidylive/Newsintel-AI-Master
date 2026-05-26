import type { NewsEvent, EventMetric } from "../types";

export function filterByType(events: NewsEvent[], type: string): NewsEvent[] {
  return events.filter((e) => e.event_type === type);
}

export function groupByMonth(
  events: NewsEvent[]
): { month: string; count: number }[] {
  const counts: Record<string, number> = {};
  events.forEach((e) => {
    if (!e.canonical_date) return;
    const month = String(e.canonical_date).slice(0, 7);
    counts[month] = (counts[month] ?? 0) + 1;
  });
  return Object.entries(counts)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([month, count]) => ({ month, count }));
}

export function groupByDistrict(
  events: NewsEvent[],
  topN = 10
): { district: string; count: number }[] {
  const counts: Record<string, number> = {};
  events.forEach((e) => {
    const k = e.district || "Unknown";
    counts[k] = (counts[k] ?? 0) + 1;
  });
  return Object.entries(counts)
    .sort(([, a], [, b]) => b - a)
    .slice(0, topN)
    .map(([district, count]) => ({ district, count }));
}

export function groupByDivision(
  events: NewsEvent[]
): { division: string; count: number }[] {
  const counts: Record<string, number> = {};
  events.forEach((e) => {
    const k = (e.division || "Unknown").replace(" Division", "");
    counts[k] = (counts[k] ?? 0) + 1;
  });
  return Object.entries(counts)
    .sort(([, a], [, b]) => b - a)
    .map(([division, count]) => ({ division, count }));
}

export function groupBySubtype(
  events: NewsEvent[]
): { name: string; value: number }[] {
  const counts: Record<string, number> = {};
  events.forEach((e) => {
    const k = e.subtype || "other";
    counts[k] = (counts[k] ?? 0) + 1;
  });
  return Object.entries(counts)
    .sort(([, a], [, b]) => b - a)
    .map(([name, value]) => ({ name, value }));
}

export function sumMetric(
  events: NewsEvent[],
  metrics: EventMetric[],
  metricName: string
): number {
  const ids = new Set(events.map((e) => e.incident_id));
  return metrics
    .filter((m) => ids.has(m.incident_id) && m.metric_name === metricName)
    .reduce((s, m) => s + (Number(m.value) || 0), 0);
}

export function metricByDistrict(
  events: NewsEvent[],
  metrics: EventMetric[],
  metricName: string,
  topN = 8
): { district: string; value: number }[] {
  const idToDistrict: Record<string, string> = {};
  events.forEach((e) => {
    idToDistrict[e.incident_id] = e.district || "Unknown";
  });
  const byDistrict: Record<string, number> = {};
  metrics
    .filter((m) => m.metric_name === metricName && idToDistrict[m.incident_id])
    .forEach((m) => {
      const d = idToDistrict[m.incident_id];
      byDistrict[d] = (byDistrict[d] ?? 0) + (Number(m.value) || 0);
    });
  return Object.entries(byDistrict)
    .sort(([, a], [, b]) => b - a)
    .slice(0, topN)
    .map(([district, value]) => ({ district, value }));
}

export function metricByMonth(
  events: NewsEvent[],
  metrics: EventMetric[],
  metricName: string
): { month: string; value: number }[] {
  const idToMonth: Record<string, string> = {};
  events.forEach((e) => {
    if (e.canonical_date) {
      idToMonth[e.incident_id] = String(e.canonical_date).slice(0, 7);
    }
  });
  const byMonth: Record<string, number> = {};
  metrics
    .filter((m) => m.metric_name === metricName && idToMonth[m.incident_id])
    .forEach((m) => {
      const mo = idToMonth[m.incident_id];
      byMonth[mo] = (byMonth[mo] ?? 0) + (Number(m.value) || 0);
    });
  return Object.entries(byMonth)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([month, value]) => ({ month, value }));
}
