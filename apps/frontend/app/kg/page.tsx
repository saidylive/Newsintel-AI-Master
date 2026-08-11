import { Suspense } from 'react'
import KnowledgeGraphView from '@/views/KnowledgeGraphView'

export default function KnowledgeGraphPage() {
  return (
    <Suspense fallback={<div className="p-4 text-sm text-gray-400">Loading…</div>}>
      <KnowledgeGraphView />
    </Suspense>
  )
}
