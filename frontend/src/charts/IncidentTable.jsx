const TYPE_BADGE = {
  accident: 'bg-amber-100 text-amber-800',
  crime: 'bg-red-100 text-red-800',
  disaster: 'bg-blue-100 text-blue-800',
  crop_report: 'bg-emerald-100 text-emerald-800',
}

export default function IncidentTable({ events, showType = false }) {
  if (!events.length) return null

  return (
    <div className="bg-white rounded-xl shadow-sm overflow-hidden">
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="bg-gray-50 border-b border-gray-100">
              <th className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide whitespace-nowrap">Date</th>
              {showType && (
                <th className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">Type</th>
              )}
              <th className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">Subtype</th>
              <th className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">District</th>
              <th className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">Division</th>
              <th className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">Summary</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-50">
            {events.map((e, i) => (
              <tr key={e.incident_id || i} className="hover:bg-gray-50 transition-colors">
                <td className="px-4 py-3 text-gray-500 text-xs whitespace-nowrap font-mono">
                  {e.canonical_date || '—'}
                </td>
                {showType && (
                  <td className="px-4 py-3">
                    <span className={`inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium ${TYPE_BADGE[e.event_type] || 'bg-gray-100 text-gray-700'}`}>
                      {e.event_type}
                    </span>
                  </td>
                )}
                <td className="px-4 py-3">
                  <span className="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-gray-100 text-gray-600">
                    {e.subtype || 'unknown'}
                  </span>
                </td>
                <td className="px-4 py-3 text-gray-800 font-medium text-xs">{e.district || '—'}</td>
                <td className="px-4 py-3 text-gray-500 text-xs">{(e.division || '').replace(' Division', '') || '—'}</td>
                <td className="px-4 py-3 text-gray-600 text-xs max-w-sm">
                  <span className="line-clamp-2" title={e.summary}>{e.summary || '—'}</span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
