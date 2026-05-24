import { useState, useEffect } from 'react'

export function useData() {
  const [events, setEvents] = useState([])
  const [metrics, setMetrics] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => {
    Promise.all([
      fetch('/staging/events').then(r => {
        if (!r.ok) throw new Error(`Events fetch failed: ${r.status}`)
        return r.json()
      }),
      fetch('/staging/metrics').then(r => {
        if (!r.ok) throw new Error(`Metrics fetch failed: ${r.status}`)
        return r.json()
      }),
    ])
      .then(([evts, mets]) => {
        setEvents(evts)
        setMetrics(mets)
      })
      .catch(err => setError(err))
      .finally(() => setLoading(false))
  }, [])

  return { events, metrics, loading, error }
}
