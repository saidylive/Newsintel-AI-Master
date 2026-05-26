'use client'
import type { NewsEvent } from '../types'
import { TYPE_CONFIG } from '../constants/theme'

export interface IncidentTableProps {
  events: NewsEvent[]
  showType?: boolean
}

const TYPE_BADGE: Record<string, string> = {
  accident:    'bg-amber-100 text-amber-700',
  crime:       'bg-red-100 text-red-700',
  disaster:    'bg-blue-100 text-blue-700',
  crop_report: 'bg-green-100 text-green-700',
  unknown:     'bg-gray-100 text-gray-600',
}

export default function IncidentTable({ events, showType = false }: IncidentTableProps) {
  const rows = events.slice(0, 50)

  return (
    <div className="rounded-xl bg-white shadow-sm overflow-hidden">
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-gray-100">
              {showType && (
                <th className="px-5 py-3 text-left text-xs font-semibold uppercase tracking-wide text-gray-500">
                  Type
                </th>
              )}
              <th className="px-5 py-3 text-left text-xs font-semibold uppercase tracking-wide text-gray-500">
                Date
              </th>
              <th className="px-5 py-3 text-left text-xs font-semibold uppercase tracking-wide text-gray-500">
                Subtype
              </th>
              <th className="px-5 py-3 text-left text-xs font-semibold uppercase tracking-wide text-gray-500">
                District
              </th>
              <th className="px-5 py-3 text-left text-xs font-semibold uppercase tracking-wide text-gray-500">
                Division
              </th>
              <th className="px-5 py-3 text-left text-xs font-semibold uppercase tracking-wide text-gray-500">
                Summary
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-50">
            {rows.map((e) => (
              <tr key={e.incident_id} className="hover:bg-gray-50">
                {showType && (
                  <td className="px-5 py-3">
                    <span
                      className={`inline-flex rounded-full px-2.5 py-0.5 text-xs font-medium capitalize ${
                        TYPE_BADGE[e.event_type] ?? TYPE_BADGE.unknown
                      }`}
                      style={{ borderLeft: `3px solid ${TYPE_CONFIG[e.event_type]?.color ?? '#6B7280'}` }}
                    >
                      {e.event_type.replace('_', ' ')}
                    </span>
                  </td>
                )}
                <td className="whitespace-nowrap px-5 py-3 text-gray-600">
                  {e.canonical_date?.slice(0, 10) ?? '—'}
                </td>
                <td className="px-5 py-3 text-gray-600 capitalize">
                  {(e.subtype || '—').replace('_', ' ')}
                </td>
                <td className="px-5 py-3 text-gray-600">{e.district || '—'}</td>
                <td className="px-5 py-3 text-gray-600">
                  {(e.division || '—').replace(' Division', '')}
                </td>
                <td className="max-w-xs truncate px-5 py-3 text-gray-500">
                  {e.summary || '—'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {events.length > 50 && (
        <div className="border-t border-gray-100 px-5 py-3 text-xs text-gray-400">
          Showing 50 of {events.length} incidents
        </div>
      )}
    </div>
  )
}
