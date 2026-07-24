'use client'
import { useCallback, useEffect, useState } from 'react'
import { useAuth, type AuthUser } from '@/auth/AuthContext'

function fmtDate(iso: string): string {
  const d = new Date(iso)
  return isNaN(d.getTime()) ? '—' : d.toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' })
}

export default function AdminUsersPage() {
  const { apiFetch, user: me } = useAuth()
  const [users, setUsers] = useState<AuthUser[]>([])
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  // create form
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [role, setRole] = useState('admin')
  const [creating, setCreating] = useState(false)

  const load = useCallback(async () => {
    setLoading(true)
    const r = await apiFetch('/api/admin/users')
    if (r.ok) setUsers(await r.json())
    else setError(`Failed to load users (${r.status})`)
    setLoading(false)
  }, [apiFetch])

  useEffect(() => {
    load()
  }, [load])

  async function createUser(e: React.FormEvent) {
    e.preventDefault()
    setCreating(true)
    setError(null)
    const r = await apiFetch('/api/admin/users', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password, role }),
    })
    if (r.ok) {
      setEmail('')
      setPassword('')
      setRole('admin')
      await load()
    } else {
      const d = await r.json().catch(() => ({}))
      setError(d.detail || `Create failed (${r.status})`)
    }
    setCreating(false)
  }

  async function toggleActive(u: AuthUser) {
    const r = await apiFetch(`/api/admin/users/${u.id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ is_active: !u.is_active }),
    })
    if (r.ok) await load()
    else {
      const d = await r.json().catch(() => ({}))
      setError(d.detail || `Update failed (${r.status})`)
    }
  }

  async function resetPassword(u: AuthUser) {
    const pw = window.prompt(`New password for ${u.email} (min 8 chars):`)
    if (!pw) return
    const r = await apiFetch(`/api/admin/users/${u.id}/reset-password`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ new_password: pw }),
    })
    if (!r.ok) {
      const d = await r.json().catch(() => ({}))
      setError(d.detail || `Reset failed (${r.status})`)
    } else {
      setError(null)
    }
  }

  return (
    <div className="space-y-6">
      {error && (
        <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">{error}</div>
      )}

      {/* Create */}
      <form onSubmit={createUser} className="rounded-xl border border-gray-100 bg-white p-5 shadow-sm">
        <p className="text-xs font-semibold uppercase tracking-wide text-gray-400 mb-3">Create user</p>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
          <input
            type="email" placeholder="email" value={email} required
            onChange={(e) => setEmail(e.target.value)}
            className="rounded-lg border border-gray-200 px-3 py-2 text-sm focus:border-indigo-400 focus:outline-none sm:col-span-2"
          />
          <input
            type="password" placeholder="password (min 8)" value={password} required minLength={8}
            onChange={(e) => setPassword(e.target.value)}
            className="rounded-lg border border-gray-200 px-3 py-2 text-sm focus:border-indigo-400 focus:outline-none"
          />
          <select
            value={role} onChange={(e) => setRole(e.target.value)}
            className="rounded-lg border border-gray-200 px-3 py-2 text-sm focus:border-indigo-400 focus:outline-none"
          >
            <option value="admin">admin</option>
            <option value="viewer">viewer</option>
          </select>
        </div>
        <button
          type="submit" disabled={creating}
          className="mt-3 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-60"
        >
          {creating ? 'Creating…' : 'Create user'}
        </button>
      </form>

      {/* List */}
      <div className="rounded-xl border border-gray-100 bg-white shadow-sm overflow-hidden">
        <table className="w-full text-sm">
          <thead className="bg-gray-50 text-gray-500 text-xs">
            <tr>
              <th className="px-4 py-2.5 text-left font-semibold">Email</th>
              <th className="px-4 py-2.5 text-left font-semibold">Role</th>
              <th className="px-4 py-2.5 text-left font-semibold">Status</th>
              <th className="px-4 py-2.5 text-left font-semibold">Created</th>
              <th className="px-4 py-2.5 text-right font-semibold">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-100">
            {loading ? (
              <tr><td colSpan={5} className="px-4 py-6 text-center text-gray-400">Loading…</td></tr>
            ) : users.map((u) => (
              <tr key={u.id}>
                <td className="px-4 py-2.5 font-medium text-gray-800">
                  {u.email}
                  {me?.id === u.id && <span className="ml-2 text-[10px] text-gray-400">(you)</span>}
                </td>
                <td className="px-4 py-2.5">
                  <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                    u.role === 'admin' ? 'bg-indigo-50 text-indigo-700' : 'bg-gray-100 text-gray-600'
                  }`}>{u.role}</span>
                </td>
                <td className="px-4 py-2.5">
                  <span className={u.is_active ? 'text-green-600' : 'text-gray-400'}>
                    {u.is_active ? '● active' : '○ inactive'}
                  </span>
                </td>
                <td className="px-4 py-2.5 text-gray-500">{fmtDate(u.created_at)}</td>
                <td className="px-4 py-2.5 text-right space-x-2">
                  <button
                    onClick={() => resetPassword(u)}
                    className="text-xs text-gray-500 hover:text-indigo-600"
                  >
                    reset password
                  </button>
                  {me?.id !== u.id && (
                    <button
                      onClick={() => toggleActive(u)}
                      className="text-xs text-gray-500 hover:text-red-600"
                    >
                      {u.is_active ? 'deactivate' : 'activate'}
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
