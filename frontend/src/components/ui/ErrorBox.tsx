'use client'

interface ErrorBoxProps {
  message: string
}

export default function ErrorBox({ message }: ErrorBoxProps) {
  return (
    <div className="rounded-xl border border-red-200 bg-red-50 p-5 text-red-700">
      <p className="font-semibold text-sm">Failed to load data</p>
      <p className="mt-1 text-xs text-red-500">{message}</p>
      <p className="mt-2 text-xs text-red-400">
        Make sure the backend is running at localhost:8000
      </p>
    </div>
  )
}
