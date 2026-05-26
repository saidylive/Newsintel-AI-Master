import { useState, useEffect } from "react";
import type { NewsEvent, EventMetric } from "../types";

export interface DataState {
  events: NewsEvent[];
  metrics: EventMetric[];
  loading: boolean;
  error: Error | null;
}

export function useData(): DataState {
  const [events, setEvents] = useState<NewsEvent[]>([]);
  const [metrics, setMetrics] = useState<EventMetric[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<Error | null>(null);

  useEffect(() => {
    Promise.all([
      fetch("/staging/events").then((r) => {
        if (!r.ok) throw new Error(`Events fetch failed: ${r.status}`);
        return r.json() as Promise<NewsEvent[]>;
      }),
      fetch("/staging/metrics").then((r) => {
        if (!r.ok) throw new Error(`Metrics fetch failed: ${r.status}`);
        return r.json() as Promise<EventMetric[]>;
      }),
    ])
      .then(([evts, mets]) => {
        setEvents(evts);
        setMetrics(mets);
      })
      .catch((err: unknown) =>
        setError(err instanceof Error ? err : new Error(String(err)))
      )
      .finally(() => setLoading(false));
  }, []);

  return { events, metrics, loading, error };
}
