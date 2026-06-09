import EventDetailView from '@/views/EventDetailView'

export default function EventDetailPage({ params }: { params: { id: string } }) {
  return <EventDetailView id={params.id} />
}
