'use client'

interface DashboardHeaderProps {
  icon: string
  title: string
  subtitle: string
  count: number
  color: string
}

export default function DashboardHeader({
  icon,
  title,
  subtitle,
  count,
  color,
}: DashboardHeaderProps) {
  return (
    <div className="flex items-center justify-between">
      <div className="flex items-center gap-3">
        <div
          className="flex h-10 w-10 items-center justify-center rounded-xl text-xl shadow-sm"
          style={{ background: `${color}18` }}
        >
          {icon}
        </div>
        <div>
          <h2 className="text-lg font-semibold text-gray-800">{title}</h2>
          <p className="text-xs text-gray-400">{subtitle}</p>
        </div>
      </div>
      <span
        className="rounded-lg px-3 py-1.5 text-xs font-semibold"
        style={{ background: `${color}15`, color }}
      >
        {count.toLocaleString()} incidents
      </span>
    </div>
  )
}
