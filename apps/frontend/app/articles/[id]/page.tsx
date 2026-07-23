import ArticleDetailView from '@/views/ArticleDetailView'

export default function ArticleDetailPage({ params }: { params: { id: string } }) {
  return <ArticleDetailView id={Number(params.id)} />
}
