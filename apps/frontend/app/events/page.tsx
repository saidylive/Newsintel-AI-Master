import { Suspense } from 'react'
import EventsListView from '@/views/EventsListView'

export default function EventsPage() {
  return (
    <Suspense fallback={<div className="p-4 text-sm text-gray-400">Loading…</div>}>
      <EventsListView />
    </Suspense>
  )
}
