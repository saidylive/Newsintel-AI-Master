'use client'
import { useCallback, useEffect, useState } from 'react'
import { useAuth } from '@/auth/AuthContext'

interface Setting {
  key: string
  label: string
  type: 'string' | 'int' | 'float' | 'bool' | 'enum'
  group: string
  description: string
  choices: string[] | null
  value: string | number | boolean
  default: string | number | boolean
  source: 'override' | 'env-default'
}

export default function AdminConfigPage() {
  const { apiFetch } = useAuth()
  const [settings, setSettings] = useState<Setting[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [savingKey, setSavingKey] = useState<string | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    const r = await apiFetch('/api/admin/config')
    if (r.ok) setSettings((await r.json()).settings)
    else setError(`Failed to load configuration (${r.status})`)
    setLoading(false)
  }, [apiFetch])

  useEffect(() => {
    load()
  }, [load])

  async function save(key: string, value: string | number | boolean) {
    setSavingKey(key)
    setError(null)
    const r = await apiFetch(`/api/admin/config/${key}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ value }),
    })
    if (!r.ok) {
      const d = await r.json().catch(() => ({}))
      setError(d.detail || `Update failed (${r.status})`)
    }
    await load()
    setSavingKey(null)
  }

  async function reset(key: string) {
    setSavingKey(key)
    await apiFetch(`/api/admin/config/${key}`, { method: 'DELETE' })
    await load()
    setSavingKey(null)
  }

  const groups = Array.from(new Set(settings.map((s) => s.group)))

  return (
    <div className="space-y-6">
      <p className="text-sm text-gray-500">
        Runtime settings override the environment defaults without a redeploy. Secrets (API keys)
        are intentionally not editable here — they stay in the environment.
      </p>

      {error && (
        <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">{error}</div>
      )}

      {loading ? (
        <p className="text-sm text-gray-400">Loading…</p>
      ) : (
        groups.map((group) => (
          <div key={group} className="rounded-xl border border-gray-100 bg-white shadow-sm overflow-hidden">
            <p className="border-b border-gray-100 bg-gray-50 px-5 py-2.5 text-xs font-semibold uppercase tracking-wide text-gray-500">
              {group}
            </p>
            <div className="divide-y divide-gray-100">
              {settings.filter((s) => s.group === group).map((s) => (
                <SettingRow
                  key={s.key} setting={s} saving={savingKey === s.key}
                  onSave={(v) => save(s.key, v)} onReset={() => reset(s.key)}
                />
              ))}
            </div>
          </div>
        ))
      )}
    </div>
  )
}

function SettingRow({
  setting, saving, onSave, onReset,
}: {
  setting: Setting
  saving: boolean
  onSave: (v: string | number | boolean) => void
  onReset: () => void
}) {
  const [draft, setDraft] = useState<string>(String(setting.value))
  useEffect(() => setDraft(String(setting.value)), [setting.value])

  const dirty = draft !== String(setting.value)
  const overridden = setting.source === 'override'

  function commit() {
    let v: string | number | boolean = draft
    if (setting.type === 'int') v = parseInt(draft, 10)
    else if (setting.type === 'float') v = parseFloat(draft)
    else if (setting.type === 'bool') v = draft === 'true'
    onSave(v)
  }

  return (
    <div className="flex items-start justify-between gap-4 px-5 py-3.5">
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-2">
          <p className="text-sm font-medium text-gray-800">{setting.label}</p>
          <code className="text-[10px] text-gray-400">{setting.key}</code>
          {overridden && (
            <span className="rounded-full bg-indigo-50 px-1.5 py-0.5 text-[10px] font-semibold text-indigo-600">
              overridden
            </span>
          )}
        </div>
        <p className="text-[11px] text-gray-400 mt-0.5">{setting.description}</p>
        {overridden && (
          <p className="text-[10px] text-gray-400 mt-0.5">env default: <code>{String(setting.default)}</code></p>
        )}
      </div>

      <div className="flex shrink-0 items-center gap-2">
        {setting.type === 'enum' && setting.choices ? (
          <select
            value={draft} onChange={(e) => setDraft(e.target.value)}
            className="rounded-lg border border-gray-200 px-2 py-1.5 text-sm focus:border-indigo-400 focus:outline-none"
          >
            {setting.choices.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        ) : setting.type === 'bool' ? (
          <select
            value={draft} onChange={(e) => setDraft(e.target.value)}
            className="rounded-lg border border-gray-200 px-2 py-1.5 text-sm focus:border-indigo-400 focus:outline-none"
          >
            <option value="true">true</option>
            <option value="false">false</option>
          </select>
        ) : (
          <input
            value={draft} onChange={(e) => setDraft(e.target.value)}
            type={setting.type === 'int' || setting.type === 'float' ? 'number' : 'text'}
            className="w-40 rounded-lg border border-gray-200 px-2 py-1.5 text-sm focus:border-indigo-400 focus:outline-none"
          />
        )}
        <button
          onClick={commit} disabled={!dirty || saving}
          className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-40"
        >
          Save
        </button>
        {overridden && (
          <button
            onClick={onReset} disabled={saving}
            className="rounded-lg border border-gray-200 px-3 py-1.5 text-xs font-medium text-gray-500 hover:bg-gray-50"
          >
            Reset
          </button>
        )}
      </div>
    </div>
  )
}
