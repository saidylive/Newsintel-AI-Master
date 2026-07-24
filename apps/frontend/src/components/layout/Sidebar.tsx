'use client'
import Link from 'next/link'
import { usePathname, useRouter } from 'next/navigation'
import { NAV_SECTIONS } from '@/constants/navigation'
import type { NavItem } from '@/constants/navigation'
import { BRAND_COLOR } from '@/constants/theme'
import { useAuth } from '@/auth/AuthContext'

function SidebarNavItem({ to, label, icon }: NavItem) {
  const pathname = usePathname()
  const isActive = pathname === to || pathname.startsWith(to + '/')

  return (
    <Link
      href={to}
      className={`group flex items-center gap-3 rounded-lg px-4 py-2.5 text-sm font-medium transition-all duration-150 ${
        isActive
          ? 'border-l-2 bg-blue-50 font-semibold text-[#465FFF]'
          : 'text-gray-600 hover:bg-gray-50 hover:text-gray-900'
      }`}
      style={isActive ? { borderLeftColor: BRAND_COLOR } : {}}
    >
      <span className="w-5 text-center text-base leading-none">{icon}</span>
      <span>{label}</span>
    </Link>
  )
}

export default function Sidebar() {
  return (
    <aside className="fixed left-0 top-0 z-50 flex h-full w-[240px] flex-col border-r border-gray-200 bg-white">
      {/* Logo area */}
      <div className="flex items-center gap-3 border-b border-gray-200 px-6 py-5">
        <div
          className="flex h-9 w-9 items-center justify-center rounded-xl font-bold text-base text-white shadow"
          style={{ background: BRAND_COLOR }}
        >
          N
        </div>
        <div>
          <p className="text-sm font-semibold leading-tight text-gray-800">NewsIntel AI</p>
          <p className="text-[11px] leading-tight text-gray-400">Event Dashboard</p>
        </div>
      </div>

      {/* Nav */}
      <nav className="flex-1 overflow-y-auto px-3 py-5 space-y-4">
        {NAV_SECTIONS.map((section) => (
          <div key={section.title}>
            <p className="mb-2 px-4 text-[11px] font-semibold uppercase tracking-widest text-gray-400">
              {section.title}
            </p>
            <div className="space-y-0.5">
              {section.items.map((item) => (
                <SidebarNavItem key={item.to} {...item} />
              ))}
            </div>
          </div>
        ))}
      </nav>

      {/* Footer — auth state */}
      <SidebarFooter />
    </aside>
  )
}

function SidebarFooter() {
  const { user, isAdmin, logout, loading } = useAuth()
  const router = useRouter()

  if (loading) {
    return <div className="border-t border-gray-200 bg-gray-50 px-4 py-4 text-[11px] text-gray-400">…</div>
  }

  if (!user) {
    return (
      <div className="border-t border-gray-200 bg-gray-50 px-4 py-4">
        <Link
          href="/login"
          className="flex items-center justify-center gap-2 rounded-lg border border-gray-200 bg-white px-3 py-2 text-xs font-semibold text-gray-700 hover:bg-gray-50"
        >
          🔑 Admin sign in
        </Link>
      </div>
    )
  }

  const initial = (user.email[0] || 'U').toUpperCase()
  return (
    <div className="border-t border-gray-200 bg-gray-50 px-3 py-4 space-y-2">
      {isAdmin && (
        <Link
          href="/admin"
          className="flex items-center gap-3 rounded-lg px-4 py-2 text-sm font-medium text-gray-600 hover:bg-gray-100 hover:text-gray-900"
        >
          <span className="w-5 text-center text-base leading-none">🛠️</span>
          <span>Administration</span>
        </Link>
      )}
      <div className="flex items-center gap-3 px-1">
        <div
          className="flex h-8 w-8 items-center justify-center rounded-full text-sm font-semibold text-white"
          style={{ background: BRAND_COLOR }}
        >
          {initial}
        </div>
        <div className="flex-1 min-w-0">
          <p className="text-xs font-medium text-gray-700 truncate">{user.email}</p>
          <p className="text-[10px] text-gray-400 truncate capitalize">{user.role}</p>
        </div>
        <button
          onClick={() => {
            logout()
            router.push('/overview')
          }}
          title="Sign out"
          className="rounded-lg px-2 py-1 text-xs text-gray-400 hover:bg-gray-100 hover:text-red-600"
        >
          ⏻
        </button>
      </div>
    </div>
  )
}
