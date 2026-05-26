'use client'
import { useState, useEffect } from 'react'
import type { AuditData } from '../types'

export interface AuditState {
  data: AuditData | null
  loading: boolean
  error: Error | null
}

export function useAudit(): AuditState {
  const [data, setData] = useState<AuditData | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<Error | null>(null)

  useEffect(() => {
    fetch('/audit/pipeline')
      .then((r) => {
        if (!r.ok) throw new Error(`Audit fetch failed: ${r.status}`)
        return r.json() as Promise<AuditData>
      })
      .then((d) => {
        setData(d)
      })
      .catch((err: unknown) =>
        setError(err instanceof Error ? err : new Error(String(err)))
      )
      .finally(() => setLoading(false))
  }, [])

  return { data, loading, error }
}
