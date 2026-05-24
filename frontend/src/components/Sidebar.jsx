import { NavLink } from 'react-router-dom'

const links = [
  { to: '/overview',   label: 'Overview',   icon: '📊', badge: null },
  { to: '/accidents',  label: 'Accidents',  icon: '🚗', color: '#F59E0B' },
  { to: '/crime',      label: 'Crime',      icon: '🔴', color: '#EF4444' },
  { to: '/disasters',  label: 'Disasters',  icon: '🌊', color: '#3B82F6' },
]

export default function Sidebar() {
  return (
    <aside className="fixed left-0 top-0 h-full w-60 bg-gray-900 text-white flex flex-col z-20">
      <div className="px-6 py-5 border-b border-gray-700/60">
        <h1 className="text-lg font-bold text-white tracking-tight">NewsIntel AI</h1>
        <p className="text-xs text-gray-400 mt-0.5">Event Dashboard</p>
      </div>

      <nav className="flex-1 px-3 py-4 space-y-0.5">
        {links.map(l => (
          <NavLink
            key={l.to}
            to={l.to}
            className={({ isActive }) =>
              `flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all ${
                isActive
                  ? 'bg-gray-700 text-white'
                  : 'text-gray-400 hover:bg-gray-800 hover:text-gray-200'
              }`
            }
          >
            <span className="w-5 text-center">{l.icon}</span>
            {l.label}
          </NavLink>
        ))}
      </nav>

      <div className="px-6 py-4 border-t border-gray-700/60">
        <p className="text-xs text-gray-500">Staging pipeline data</p>
        <p className="text-xs text-gray-600 mt-0.5">Pass-2 extracted events</p>
      </div>
    </aside>
  )
}
