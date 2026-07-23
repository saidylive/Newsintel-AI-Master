'use client'
import { useState, useEffect, useCallback } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import type { ArticleListItem, ArticleListResponse, ArticlePipelineStatus } from '../types'
import PipelineStatusBadge from '../components/ui/PipelineStatusBadge'
import { BRAND_COLOR } from '../constants/theme'

const STATUS_OPTIONS: { value: string; label: string }[] = [
  { value: '',            label: 'All statuses' },
  { value: 'unprocessed', label: 'Pending' },
  { value: 'filtered',    label: 'Prefilter Rejected' },
  { value: 'no_event',    label: 'No Event' },
  { value: 'done',        label: 'Done' },
  { value: 'error',       label: 'Error' },
]

function fmt(dt: string | null) {
  if (!dt) return '—'
  return new Date(dt).toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' })
}

function Skeleton() {
  return (
    <tr>
      {Array.from({ length: 7 }).map((_, i) => (
        <td key={i} className="px-4 py-3">
          <div className="h-3 rounded bg-gray-100 animate-pulse" style={{ width: `${60 + (i * 17) % 40}%` }} />
        </td>
      ))}
    </tr>
  )
}

export default function ArticlesListView() {
  const router = useRouter()
  const params = useSearchParams()

  const [data, setData] = useState<ArticleListResponse | null>(null)
  const [sources, setSources] = useState<string[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  // Filter state (controlled from URL params)
  const page    = Number(params.get('page') || 1)
  const source  = params.get('source') || ''
  const status  = params.get('status') || ''
  const dateFrom = params.get('date_from') || ''
  const dateTo   = params.get('date_to') || ''
  const q        = params.get('q') || ''

  // Local search input (debounced before pushing to URL)
  const [searchInput, setSearchInput] = useState(q)

  const pushParams = useCallback((overrides: Record<string, string>) => {
    const next = new URLSearchParams({
      ...(source    && { source }),
      ...(status    && { status }),
      ...(dateFrom  && { date_from: dateFrom }),
      ...(dateTo    && { date_to: dateTo }),
      ...(q         && { q }),
      page: '1',
      ...overrides,
    })
    router.push(`/articles?${next.toString()}`)
  }, [router, source, status, dateFrom, dateTo, q])

  // Fetch articles
  useEffect(() => {
    setLoading(true)
    const qs = new URLSearchParams({ page: String(page), limit: '50' })
    if (source)   qs.set('source',    source)
    if (status)   qs.set('status',    status)
    if (dateFrom) qs.set('date_from', dateFrom)
    if (dateTo)   qs.set('date_to',   dateTo)
    if (q)        qs.set('q',         q)

    fetch(`/api/articles?${qs}`)
      .then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json() })
      .then((d: ArticleListResponse) => { setData(d); setError(null) })
      .catch(e => setError(String(e)))
      .finally(() => setLoading(false))
  }, [page, source, status, dateFrom, dateTo, q])

  // Fetch sources once
  useEffect(() => {
    fetch('/api/articles/sources')
      .then(r => r.json())
      .then(setSources)
      .catch(() => {})
  }, [])

  // Debounce search
  useEffect(() => {
    const id = setTimeout(() => {
      if (searchInput !== q) pushParams({ q: searchInput, page: '1' })
    }, 400)
    return () => clearTimeout(id)
  }, [searchInput]) // eslint-disable-line react-hooks/exhaustive-deps

  const totalPages = data?.pages ?? 1

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-lg font-semibold text-gray-900">Articles</h1>
          <p className="text-xs text-gray-400">
            {data ? `${data.total.toLocaleString()} articles` : 'Loading…'}
          </p>
        </div>
      </div>

      {/* Filters */}
      <div className="flex flex-wrap gap-2">
        {/* Search */}
        <div className="relative min-w-[220px]">
          <svg className="absolute left-3 top-2.5 h-3.5 w-3.5 text-gray-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
          </svg>
          <input
            type="text"
            placeholder="Search titles…"
            value={searchInput}
            onChange={e => setSearchInput(e.target.value)}
            className="w-full rounded-lg border border-gray-200 pl-8 pr-3 py-2 text-xs text-gray-700 placeholder-gray-400 focus:border-blue-400 focus:outline-none"
          />
        </div>

        {/* Source */}
        <select
          value={source}
          onChange={e => pushParams({ source: e.target.value })}
          className="rounded-lg border border-gray-200 px-3 py-2 text-xs text-gray-700 focus:border-blue-400 focus:outline-none"
        >
          <option value="">All sources</option>
          {sources.map(s => <option key={s} value={s}>{s}</option>)}
        </select>

        {/* Status */}
        <select
          value={status}
          onChange={e => pushParams({ status: e.target.value })}
          className="rounded-lg border border-gray-200 px-3 py-2 text-xs text-gray-700 focus:border-blue-400 focus:outline-none"
        >
          {STATUS_OPTIONS.map(o => <option key={o.value} value={o.value}>{o.label}</option>)}
        </select>

        {/* Date from */}
        <input
          type="date"
          value={dateFrom}
          onChange={e => pushParams({ date_from: e.target.value })}
          className="rounded-lg border border-gray-200 px-3 py-2 text-xs text-gray-700 focus:border-blue-400 focus:outline-none"
        />
        <input
          type="date"
          value={dateTo}
          onChange={e => pushParams({ date_to: e.target.value })}
          className="rounded-lg border border-gray-200 px-3 py-2 text-xs text-gray-700 focus:border-blue-400 focus:outline-none"
        />

        {/* Clear */}
        {(source || status || dateFrom || dateTo || q) && (
          <button
            onClick={() => { setSearchInput(''); router.push('/articles') }}
            className="rounded-lg border border-gray-200 px-3 py-2 text-xs text-gray-500 hover:bg-gray-50"
          >
            Clear filters
          </button>
        )}
      </div>

      {error && (
        <div className="rounded-lg bg-red-50 px-4 py-3 text-sm text-red-700">{error}</div>
      )}

      {/* Table */}
      <div className="overflow-hidden rounded-xl border border-gray-100 bg-white shadow-sm">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-gray-100 bg-gray-50 text-left text-[11px] font-semibold uppercase tracking-wider text-gray-400">
              <th className="px-4 py-3">Title</th>
              <th className="px-4 py-3">Source</th>
              <th className="px-4 py-3">Lang</th>
              <th className="px-4 py-3">Published</th>
              <th className="px-4 py-3">Words</th>
              <th className="px-4 py-3">Pipeline</th>
              <th className="px-4 py-3">Events</th>
              <th className="px-4 py-3" />
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-50">
            {loading
              ? Array.from({ length: 12 }).map((_, i) => <Skeleton key={i} />)
              : data?.items.map(row => (
                  <ArticleRow
                    key={row.id}
                    row={row}
                    onClick={() => router.push(`/articles/${row.id}`)}
                  />
                ))
            }
            {!loading && data?.items.length === 0 && (
              <tr>
                <td colSpan={8} className="px-4 py-10 text-center text-sm text-gray-400">
                  No articles match the current filters.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* Pagination */}
      {data && totalPages > 1 && (
        <Pagination page={page} totalPages={totalPages} total={data.total} limit={data.limit} onPage={p => pushParams({ page: String(p) })} />
      )}
    </div>
  )
}

function ArticleRow({ row, onClick }: { row: ArticleListItem; onClick: () => void }) {
  return (
    <tr
      className="cursor-pointer transition-colors hover:bg-blue-50/40"
      onClick={onClick}
    >
      <td className="max-w-[280px] px-4 py-3">
        <p className="truncate text-xs font-medium text-gray-800" title={row.title ?? '—'}>
          {row.title ?? <span className="text-gray-400 italic">No title</span>}
        </p>
        <p className="mt-0.5 truncate text-[10px] text-gray-400">{row.external_id ?? ''}</p>
      </td>
      <td className="px-4 py-3 text-xs text-gray-600">{row.source ?? '—'}</td>
      <td className="px-4 py-3">
        <span className="rounded bg-gray-100 px-1.5 py-0.5 text-[10px] font-mono text-gray-500">
          {row.language ?? '—'}
        </span>
      </td>
      <td className="px-4 py-3 text-xs text-gray-500 whitespace-nowrap">{fmt(row.published_at)}</td>
      <td className="px-4 py-3 text-xs text-gray-500">{row.word_count?.toLocaleString() ?? '—'}</td>
      <td className="px-4 py-3">
        <PipelineStatusBadge status={row.pipeline_status} />
      </td>
      <td className="px-4 py-3 text-xs text-gray-600">
        {row.events_count > 0
          ? <span className="font-semibold text-green-700">{row.events_count}</span>
          : <span className="text-gray-300">0</span>
        }
      </td>
      <td className="px-4 py-3">
        <span className="text-xs text-blue-500 hover:text-blue-700">View →</span>
      </td>
    </tr>
  )
}

function Pagination({ page, totalPages, total, limit, onPage }: {
  page: number; totalPages: number; total: number; limit: number; onPage: (p: number) => void
}) {
  const from = (page - 1) * limit + 1
  const to = Math.min(page * limit, total)
  const pages = buildPageList(page, totalPages)

  return (
    <div className="flex items-center justify-between text-xs text-gray-500">
      <span>Showing {from.toLocaleString()}–{to.toLocaleString()} of {total.toLocaleString()}</span>
      <div className="flex items-center gap-1">
        <PageBtn disabled={page <= 1} onClick={() => onPage(page - 1)}>← Prev</PageBtn>
        {pages.map((p, i) =>
          p === '…'
            ? <span key={`ellipsis-${i}`} className="px-2 text-gray-300">…</span>
            : (
              <PageBtn
                key={p}
                active={p === page}
                onClick={() => onPage(p as number)}
              >
                {p}
              </PageBtn>
            )
        )}
        <PageBtn disabled={page >= totalPages} onClick={() => onPage(page + 1)}>Next →</PageBtn>
      </div>
    </div>
  )
}

function PageBtn({ children, active, disabled, onClick }: {
  children: React.ReactNode; active?: boolean; disabled?: boolean; onClick?: () => void
}) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      className={`min-w-[28px] rounded px-2 py-1 text-xs font-medium transition-colors ${
        active
          ? 'bg-[#465FFF] text-white'
          : disabled
            ? 'cursor-not-allowed text-gray-300'
            : 'text-gray-600 hover:bg-gray-100'
      }`}
      style={active ? { background: BRAND_COLOR } : {}}
    >
      {children}
    </button>
  )
}

function buildPageList(current: number, total: number): (number | '…')[] {
  if (total <= 7) return Array.from({ length: total }, (_, i) => i + 1)
  const pages: (number | '…')[] = [1]
  if (current > 3) pages.push('…')
  for (let p = Math.max(2, current - 1); p <= Math.min(total - 1, current + 1); p++) pages.push(p)
  if (current < total - 2) pages.push('…')
  pages.push(total)
  return pages
}
