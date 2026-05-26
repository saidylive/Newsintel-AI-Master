import Sidebar from './Sidebar'
import TopHeader from './TopHeader'

export default function Layout({ children }) {
  return (
    <div className="flex min-h-screen bg-[#F1F5F9]">
      <Sidebar />
      <div className="flex flex-1 flex-col ml-[240px] min-h-screen">
        <TopHeader />
        <main className="flex-1 p-6">
          {children}
        </main>
      </div>
    </div>
  )
}
