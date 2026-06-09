'use client'
import { useState, useMemo, useCallback, useEffect } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import { useEvents } from '../hooks/useEvents'
import Spinner from '../components/ui/Spinner'
import ErrorBox from '../components/ui/ErrorBox'
import { TYPE_CONFIG, BRAND_COLOR } from '../constants/theme'

const PAGE_SIZE = 50

const TYPE_OPTIONS = [
  { value: '',             label: 'All types' },
  { value: 'accident',    label: 'Accident' },
  { value: 'crime',       label: 'Crime' },
  { value: 'disaster',    label: 'Disaster' },
  { value: 'crop_report', label: 'Crop Report' },
]

type SortKey = 'canonical_date' | 'top_confidence' | 'member_count'

function TypeBadge({ type }: { type: string }) {
  const cfg = TYPE_CONFIG[type] ?? { color: '#9CA3AF', icon: '●', label: type }
  return (
    <span
      className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold"
      style={{ background: cfg.color + '18', color: cfg.color }}
    >
      {cfg.icon} {cfg.label}
    </span>
  )
}

function ConfidencePill({ value }: { value: number }) {
  const pct   = Math.round((value ?? 0) * 100)
  const color = pct >= 85 ? '#10B981' : pct >= 60 ? '#F59E0B' : '#EF4444'
  return <span className="text-xs font-semibold" style={{ color }}>{pct}%</span>
}

export default function EventsListView() {
  const router  = useRouter()
  const params  = useSearchParams()
  const { events, loading, error } = useEvents()

  // ── All filter / sort / page state lives in the URL ───────────────────
  const typeFilter = params.get('type')   || ''
  const source     = params.get('source') || ''
  const dateFrom   = params.get('from')   || ''
  const dateTo     = params.get('to')     || ''
  const q          = params.get('q')      || ''
  const page       = Math.max(1, Number(params.get('page') || 1))
  const sortKey    = (params.get('sort') as SortKey) || 'canonical_date'
  const sortDesc   = (params.get('dir') || 'desc') === 'desc'

  // Local search input — syncs to URL only on change (avoids pushing on every keystroke)
  const [searchInput, setSearchInput] = useState(q)
  useEffect(() => { setSearchInput(q) }, [q])

  // ── URL helper ────────────────────────────────────────────────────────
  const pushParams = useCallback(
    (overrides: Record<string, string>) => {
      const next = new URLSearchParams({
        ...(typeFilter && { type: typeFilter }),
        ...(source     && { source }),
        ...(dateFrom   && { from: dateFrom }),
        ...(dateTo     && { to: dateTo }),
        ...(q          && { q }),
        ...(sortKey !== 'canonical_date' && { sort: sortKey }),
        ...(!sortDesc  && { dir: 'asc' }),
        ...Object.fromEntries(
          Object.entries(overrides).filter(([, v]) => v !== ''),
        ),
      })
      // Remove keys explicitly set to ''
      Object.entries(overrides).forEach(([k, v]) => { if (!v) next.delete(k) })
      router.replace(`/events${next.toString() ? `?${next}` : ''}`)
    },
    [router, typeFilter, source, dateFrom, dateTo, q, sortKey, sortDesc],
  )

  function setType(v: string)     { pushParams({ type: v,   page: '' }) }
  function setSource(v: string)   { pushParams({ source: v, page: '' }) }
  function setDateFrom(v: string) { pushParams({ from: v,   page: '' }) }
  function setDateTo(v: string)   { pushParams({ to: v,     page: '' }) }
  function setPage(n: number)     { pushParams({ page: String(n) }) }
  function setSearch(v: string)   { pushParams({ q: v,      page: '' }) }

  function handleSort(key: SortKey) {
    if (sortKey === key) pushParams({ dir: sortDesc ? 'asc' : 'desc', page: '' })
    else pushParams({ sort: key, dir: 'desc', page: '' })
  }

  function clearFilters() {
    setSearchInput('')
    router.replace('/events')
  }

  // ── Derived data ──────────────────────────────────────────────────────
  const publishers = useMemo(() => {
    const set = new Set<string>()
    for (const e of events as any[])
      for (const p of e.source_publishers ?? []) if (p && p !== 'unknown') set.add(p)
    return Array.from(set).sort()
  }, [events])

  const filtered = useMemo(() => {
    let result = events as any[]
    if (typeFilter) result = result.filter((e) => e.event_type === typeFilter)
    if (source)     result = result.filter((e) => (e.source_publishers ?? []).includes(source))
    if (dateFrom)   result = result.filter((e) => e.canonical_date && e.canonical_date >= dateFrom)
    if (dateTo)     result = result.filter((e) => e.canonical_date && e.canonical_date <= dateTo)
    if (q.trim()) {
      const lq = q.toLowerCase()
      result = result.filter(
        (e) =>
          e.summary?.toLowerCase().includes(lq) ||
          e.district?.toLowerCase().includes(lq) ||
          e.division?.toLowerCase().includes(lq) ||
          e.location_text?.toLowerCase().includes(lq) ||
          e.subtype?.toLowerCase().includes(lq),
      )
    }
    return [...result].sort((a, b) => {
      const va = a[sortKey] ?? ''
      const vb = b[sortKey] ?? ''
      if (va < vb) return sortDesc ? 1 : -1
      if (va > vb) return sortDesc ? -1 : 1
      return 0
    })
  }, [events, typeFilter, source, dateFrom, dateTo, q, sortKey, sortDesc])

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE))
  const pageItems  = filtered.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE)

  function SortIcon({ k }: { k: SortKey }) {
    if (sortKey !== k) return <span className="text-gray-300 ml-1">↕</span>
    return <span className="ml-1" style={{ color: BRAND_COLOR }}>{sortDesc ? '↓' : '↑'}</span>
  }

  const hasActiveFilters = !!(typeFilter || source || dateFrom || dateTo || q)

  // ── Render ─────────────────────────────────────────────────────────────
  if (loading) return <Spinner />
  if (error)   return <ErrorBox message={error.message} />

  const typeCounts = TYPE_OPTIONS.slice(1).reduce<Record<string, number>>((acc, o) => {
    acc[o.value] = events.filter((e: any) => e.event_type === o.value).length
    return acc
  }, {})

  return (
    <div className="space-y-4">
      {/* ── Header ──────────────────────────────────────────────── */}
      <div className="flex items-start justify-between gap-4 flex-wrap">
        <div>
          <h1 className="text-xl font-bold text-gray-900">All Events</h1>
          <p className="text-sm text-gray-500 mt-0.5">
            {filtered.length.toLocaleString()} of {events.length.toLocaleString()} extracted incidents
          </p>
        </div>
        {/* Type pills */}
        <div className="flex items-center gap-2 flex-wrap justify-end">
          {TYPE_OPTIONS.map((o) => {
            const cfg    = o.value ? TYPE_CONFIG[o.value] : null
            const active = typeFilter === o.value
            const count  = o.value ? typeCounts[o.value] : events.length
            return (
              <button
                key={o.value}
                onClick={() => setType(o.value)}
                className={`rounded-full px-3 py-1 text-xs font-semibold transition-all border ${
                  active
                    ? 'border-transparent text-white shadow'
                    : 'border-gray-200 text-gray-600 bg-white hover:bg-gray-50'
                }`}
                style={active ? { background: cfg?.color ?? BRAND_COLOR } : {}}
              >
                {cfg ? `${cfg.icon} ` : ''}{o.label} ({(count ?? 0).toLocaleString()})
              </button>
            )
          })}
        </div>
      </div>

      {/* ── Filters bar ─────────────────────────────────────────── */}
      <div className="flex flex-wrap items-center gap-3">
        {/* Search */}
        <div className="relative">
          <span className="absolute inset-y-0 left-3 flex items-center text-gray-400 text-sm">🔍</span>
          <input
            type="text"
            value={searchInput}
            onChange={(e) => setSearchInput(e.target.value)}
            onBlur={() => { if (searchInput !== q) setSearch(searchInput) }}
            onKeyDown={(e) => { if (e.key === 'Enter') setSearch(searchInput) }}
            placeholder="Search summary, location…"
            className="w-56 rounded-lg border border-gray-200 bg-white py-2 pl-8 pr-3 text-sm outline-none focus:border-blue-400 focus:ring-1 focus:ring-blue-100"
          />
          {searchInput && (
            <button
              onClick={() => { setSearchInput(''); setSearch('') }}
              className="absolute inset-y-0 right-2 flex items-center text-gray-400 hover:text-gray-600 text-xs"
            >✕</button>
          )}
        </div>

        {/* Source */}
        <select
          value={source}
          onChange={(e) => setSource(e.target.value)}
          className="rounded-lg border border-gray-200 bg-white py-2 pl-3 pr-8 text-sm outline-none focus:border-blue-400 focus:ring-1 focus:ring-blue-100 text-gray-700"
        >
          <option value="">All sources</option>
          {publishers.map((p) => <option key={p} value={p}>{p}</option>)}
        </select>

        {/* Date from */}
        <div className="flex items-center gap-1.5">
          <label className="text-xs text-gray-500 font-medium whitespace-nowrap">From</label>
          <input
            type="date" value={dateFrom}
            onChange={(e) => setDateFrom(e.target.value)}
            className="rounded-lg border border-gray-200 bg-white py-2 px-3 text-sm outline-none focus:border-blue-400 focus:ring-1 focus:ring-blue-100 text-gray-700"
          />
        </div>

        {/* Date to */}
        <div className="flex items-center gap-1.5">
          <label className="text-xs text-gray-500 font-medium whitespace-nowrap">To</label>
          <input
            type="date" value={dateTo}
            onChange={(e) => setDateTo(e.target.value)}
            className="rounded-lg border border-gray-200 bg-white py-2 px-3 text-sm outline-none focus:border-blue-400 focus:ring-1 focus:ring-blue-100 text-gray-700"
          />
        </div>

        {/* Clear */}
        {hasActiveFilters && (
          <button
            onClick={clearFilters}
            className="rounded-lg border border-gray-200 bg-white px-3 py-2 text-xs font-medium text-gray-500 hover:bg-gray-50 transition-colors"
          >
            Clear filters
          </button>
        )}
      </div>

      {/* ── Table ───────────────────────────────────────────────── */}
      <div className="rounded-xl border border-gray-200 bg-white overflow-hidden shadow-sm">
        <table className="w-full text-sm">
          <thead className="border-b border-gray-100 bg-gray-50 text-xs font-semibold uppercase tracking-wide text-gray-500">
            <tr>
              <th className="px-4 py-3 text-left">Type</th>
              <th className="px-4 py-3 text-left">Subtype</th>
              <th className="px-4 py-3 text-left cursor-pointer hover:text-gray-800 select-none"
                  onClick={() => handleSort('canonical_date')}>
                Date <SortIcon k="canonical_date" />
              </th>
              <th className="px-4 py-3 text-left">Location</th>
              <th className="px-4 py-3 text-left">Source</th>
              <th className="px-4 py-3 text-right cursor-pointer hover:text-gray-800 select-none"
                  onClick={() => handleSort('member_count')}>
                Articles <SortIcon k="member_count" />
              </th>
              <th className="px-4 py-3 text-right cursor-pointer hover:text-gray-800 select-none"
                  onClick={() => handleSort('top_confidence')}>
                Conf <SortIcon k="top_confidence" />
              </th>
              <th className="px-4 py-3 text-left">Summary</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-50">
            {pageItems.length === 0 ? (
              <tr>
                <td colSpan={8} className="px-4 py-12 text-center text-sm text-gray-400">
                  No events match your filters.
                  {hasActiveFilters && (
                    <button onClick={clearFilters} className="ml-2 text-blue-500 hover:underline">
                      Clear filters
                    </button>
                  )}
                </td>
              </tr>
            ) : pageItems.map((ev: any) => {
              const location = [ev.district, ev.division].filter(Boolean).join(', ')
                || ev.location_text || '—'
              const srcLabel = (ev.source_publishers ?? [])
                .filter((p: string) => p !== 'unknown').join(', ') || '—'
              return (
                <tr
                  key={ev.incident_id}
                  onClick={() => router.push(`/events/${ev.incident_id}`)}
                  className="cursor-pointer hover:bg-blue-50 transition-colors"
                >
                  <td className="px-4 py-3 whitespace-nowrap"><TypeBadge type={ev.event_type} /></td>
                  <td className="px-4 py-3 text-gray-600 capitalize">{ev.subtype || '—'}</td>
                  <td className="px-4 py-3 text-gray-700 whitespace-nowrap">
                    {ev.canonical_date ? ev.canonical_date.slice(0, 10) : '—'}
                  </td>
                  <td className="px-4 py-3 text-gray-600 max-w-[160px] truncate" title={location}>
                    {location}
                  </td>
                  <td className="px-4 py-3 text-gray-500 text-xs whitespace-nowrap">{srcLabel}</td>
                  <td className="px-4 py-3 text-right text-gray-700 font-medium">
                    {ev.member_count ?? 1}
                  </td>
                  <td className="px-4 py-3 text-right"><ConfidencePill value={ev.top_confidence} /></td>
                  <td className="px-4 py-3 text-gray-600 max-w-[300px] truncate" title={ev.summary}>
                    {ev.summary || '—'}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      {/* ── Pagination ──────────────────────────────────────────── */}
      {totalPages > 1 && (
        <div className="flex items-center justify-between text-sm text-gray-500">
          <span>
            Showing {((page - 1) * PAGE_SIZE + 1).toLocaleString()}–
            {Math.min(page * PAGE_SIZE, filtered.length).toLocaleString()} of{' '}
            {filtered.length.toLocaleString()}
          </span>
          <div className="flex items-center gap-1">
            <button
              onClick={() => setPage(Math.max(1, page - 1))}
              disabled={page === 1}
              className="rounded px-2 py-1 hover:bg-gray-100 disabled:opacity-30"
            >‹ Prev</button>
            {Array.from({ length: Math.min(totalPages, 7) }, (_, i) => {
              const pg = totalPages <= 7 ? i + 1 : page <= 4 ? i + 1 : page + i - 3
              if (pg < 1 || pg > totalPages) return null
              return (
                <button key={pg} onClick={() => setPage(pg)}
                  className={`rounded px-2.5 py-1 text-xs font-medium ${
                    pg === page ? 'text-white shadow' : 'hover:bg-gray-100 text-gray-600'
                  }`}
                  style={pg === page ? { background: BRAND_COLOR } : {}}>
                  {pg}
                </button>
              )
            })}
            <button
              onClick={() => setPage(Math.min(totalPages, page + 1))}
              disabled={page === totalPages}
              className="rounded px-2 py-1 hover:bg-gray-100 disabled:opacity-30"
            >Next ›</button>
          </div>
        </div>
      )}
    </div>
  )
}
