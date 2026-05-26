import { NavLink } from 'react-router-dom'

const NAV_DASHBOARDS = [
  { to: '/overview',   label: 'Overview',       icon: '⬡',  emoji: true },
  { to: '/accidents',  label: 'Accidents',      icon: '🚗',  emoji: true },
  { to: '/crime',      label: 'Crime',          icon: '🔴',  emoji: true },
  { to: '/disasters',  label: 'Disasters',      icon: '🌊',  emoji: true },
  { to: '/crops',      label: 'Crop Reports',   icon: '🌾',  emoji: true },
]

const NAV_SYSTEM = [
  { to: '/audit',      label: 'Pipeline Audit', icon: '🔭',  emoji: true },
]

function NavItem({ to, label, icon }) {
  return (
    <NavLink
      to={to}
      className={({ isActive }) =>
        `group flex items-center gap-3 rounded-lg px-4 py-2.5 text-sm font-medium transition-all duration-150 ${
          isActive
            ? 'bg-[#465FFF] text-white shadow-sm'
            : 'text-slate-400 hover:bg-white/5 hover:text-white'
        }`
      }
    >
      <span className="w-5 text-center text-base leading-none">{icon}</span>
      <span>{label}</span>
    </NavLink>
  )
}

export default function Sidebar() {
  return (
    <aside className="fixed left-0 top-0 z-50 flex h-full w-[240px] flex-col bg-[#1C2434]">
      {/* Logo */}
      <div className="flex items-center gap-3 px-6 py-5 border-b border-white/5">
        <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#465FFF] text-white font-bold text-base shadow">
          N
        </div>
        <div>
          <p className="text-sm font-semibold text-white leading-tight">NewsIntel AI</p>
          <p className="text-[11px] text-slate-400 leading-tight">Event Dashboard</p>
        </div>
      </div>

      {/* Nav */}
      <nav className="flex-1 overflow-y-auto px-3 py-5 space-y-0.5">
        {/* Dashboards section */}
        <p className="mb-2 px-4 text-[10px] font-semibold uppercase tracking-widest text-slate-500">
          Dashboards
        </p>
        {NAV_DASHBOARDS.map(item => (
          <NavItem key={item.to} {...item} />
        ))}

        {/* System section */}
        <div className="my-4 border-t border-white/5" />
        <p className="mb-2 px-4 text-[10px] font-semibold uppercase tracking-widest text-slate-500">
          System
        </p>
        {NAV_SYSTEM.map(item => (
          <NavItem key={item.to} {...item} />
        ))}
      </nav>

      {/* Footer */}
      <div className="border-t border-white/5 px-4 py-4">
        <div className="flex items-center gap-3">
          <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#465FFF]/20 text-sm font-semibold text-[#465FFF]">
            A
          </div>
          <div className="flex-1 min-w-0">
            <p className="text-xs font-medium text-white truncate">Analyst</p>
            <p className="text-[10px] text-slate-500 truncate">Staging pipeline</p>
          </div>
        </div>
      </div>
    </aside>
  )
}
