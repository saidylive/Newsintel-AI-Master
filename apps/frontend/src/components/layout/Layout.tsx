import type { ReactNode } from 'react'
import Sidebar from './Sidebar'
import TopHeader from './TopHeader'

interface LayoutProps {
  children: ReactNode
}

export default function Layout({ children }: LayoutProps) {
  return (
    <div className="flex min-h-screen bg-[#F1F5F9]">
      <Sidebar />
      <div className="ml-[240px] flex flex-1 flex-col min-h-screen">
        <TopHeader />
        <main className="flex-1 p-6">
          {children}
        </main>
      </div>
    </div>
  )
}
