import type { ArticlePipelineStatus } from '../../types'

const CONFIG: Record<ArticlePipelineStatus, { label: string; bg: string; text: string }> = {
  unprocessed: { label: 'Pending',           bg: 'bg-gray-100',    text: 'text-gray-500' },
  filtered:    { label: 'Prefilter Reject',  bg: 'bg-orange-50',   text: 'text-orange-600' },
  no_event:    { label: 'No Event',          bg: 'bg-yellow-50',   text: 'text-yellow-700' },
  done:        { label: 'Done',              bg: 'bg-green-50',    text: 'text-green-700' },
  error:       { label: 'Error',             bg: 'bg-red-50',      text: 'text-red-600' },
}

export default function PipelineStatusBadge({ status }: { status: ArticlePipelineStatus }) {
  const c = CONFIG[status] ?? CONFIG.unprocessed
  return (
    <span className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${c.bg} ${c.text}`}>
      {c.label}
    </span>
  )
}
