'use client'

interface SpinnerProps {
  color?: string
}

export default function Spinner({ color = '#465FFF' }: SpinnerProps) {
  return (
    <div className="flex h-64 items-center justify-center">
      <div className="text-center">
        <div
          className="mx-auto mb-3 h-8 w-8 animate-spin rounded-full border-2 border-t-transparent"
          style={{ borderColor: `${color} transparent transparent transparent` }}
        />
        <p className="text-sm text-gray-400">Loading data…</p>
      </div>
    </div>
  )
}
