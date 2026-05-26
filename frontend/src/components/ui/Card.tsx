'use client'
import type { ReactNode } from 'react'

interface CardProps {
  children: ReactNode
  className?: string
  title?: string
}

export default function Card({ children, className = '', title }: CardProps) {
  return (
    <div className={`rounded-xl bg-white p-5 shadow-sm ${className}`}>
      {title && (
        <h3 className="mb-3 text-sm font-semibold text-gray-700">{title}</h3>
      )}
      {children}
    </div>
  )
}
