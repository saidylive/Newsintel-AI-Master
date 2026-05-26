import { useLocation } from 'react-router-dom'

const PAGE_META = {
  '/overview':  { title: 'Global Intelligence Dashboard',  subtitle: 'Extracted events across Bangladesh — all types' },
  '/accidents': { title: 'Accident Dashboard',             subtitle: 'Road, rail, and transport incidents' },
  '/crime':     { title: 'Crime Dashboard',                subtitle: 'Criminal incidents and law enforcement actions' },
  '/disasters': { title: 'Disaster Dashboard',             subtitle: 'Natural and man-made disaster events' },
  '/crops':     { title: 'Crop Production Reports',        subtitle: 'Agricultural data, harvest reports, and crop damage' },
  '/audit':     { title: 'Pipeline Audit',                 subtitle: 'End-to-end data flow: raw crawl → final incidents' },
}

function TodayBadge() {
  const now = new Date()
  const label = now.toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' })
  return (
    <span className="flex items-center gap-1.5 rounded-lg border border-gray-200 bg-white px-3 py-2 text-xs font-medium text-gray-600 shadow-xs">
      <svg className="h-3.5 w-3.5 text-gray-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
          d="M8 7V3m8 4V3m-9 8h10M5 21h14a2 2 0 002-2V7a2 2 0 00-2-2H5a2 2 0 00-2 2v12a2 2 0 002 2z" />
      </svg>
      {label}
    </span>
  )
}

export default function TopHeader() {
  const { pathname } = useLocation()
  const meta = PAGE_META[pathname] ?? { title: 'NewsIntel AI', subtitle: '' }

  return (
    <header className="sticky top-0 z-40 flex h-[64px] items-center justify-between border-b border-gray-200 bg-white px-6 shadow-sm">
      {/* Left: page title */}
      <div className="min-w-0">
        <h1 className="text-base font-semibold text-gray-800 leading-tight truncate">
          {meta.title}
        </h1>
        {meta.subtitle && (
          <p className="text-xs text-gray-400 leading-tight mt-0.5 truncate">{meta.subtitle}</p>
        )}
      </div>

      {/* Right: date + actions */}
      <div className="flex items-center gap-3 flex-shrink-0">
        <TodayBadge />

        <button className="flex items-center gap-2 rounded-lg bg-[#465FFF] px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-[#3451e4] transition-colors">
          <svg className="h-3.5 w-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
              d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
          </svg>
          Export Report
        </button>

        {/* User avatar */}
        <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#465FFF] text-xs font-bold text-white shadow-sm">
          A
        </div>
      </div>
    </header>
  )
}
