'use client'

interface StatCardProps {
  title: string
  value: number
  color: string
  icon: string
  subtitle?: string
}

export default function StatCard({ title, value, color, icon, subtitle }: StatCardProps) {
  return (
    <div className="relative overflow-hidden rounded-xl bg-white p-5 shadow-sm">
      {/* Colored top accent bar */}
      <div
        className="absolute inset-x-0 top-0 h-1 rounded-t-xl"
        style={{ background: color }}
      />

      <div className="flex items-start justify-between pt-1">
        <div className="flex-1 min-w-0">
          <p className="text-xs font-medium uppercase tracking-wide text-gray-400">
            {title}
          </p>
          <h4 className="mt-2 text-2xl font-bold text-gray-800 tabular-nums">
            {value.toLocaleString()}
          </h4>
          {subtitle && (
            <p className="mt-1 text-xs text-gray-400">{subtitle}</p>
          )}
        </div>

        {/* Icon circle */}
        <div
          className="flex h-11 w-11 flex-shrink-0 items-center justify-center rounded-xl text-xl"
          style={{ backgroundColor: `${color}18` }}
        >
          {icon}
        </div>
      </div>
    </div>
  )
}
