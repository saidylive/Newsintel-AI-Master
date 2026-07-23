import { Suspense } from 'react'
import ArticlesListView from '@/views/ArticlesListView'

export default function ArticlesPage() {
  return (
    <Suspense fallback={<div className="p-4 text-sm text-gray-400">Loading…</div>}>
      <ArticlesListView />
    </Suspense>
  )
}
