'use client'
import { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react'

export interface AuthUser {
  id: number
  email: string
  full_name: string | null
  role: string
  is_active: boolean
  created_at: string
}

interface AuthContextValue {
  user: AuthUser | null
  loading: boolean
  isAdmin: boolean
  login: (email: string, password: string) => Promise<void>
  logout: () => void
  /** fetch() that attaches the access token and transparently refreshes once on 401. */
  apiFetch: (input: string, init?: RequestInit) => Promise<Response>
}

const ACCESS_KEY = 'ni_access_token'
const REFRESH_KEY = 'ni_refresh_token'

const AuthContext = createContext<AuthContextValue | null>(null)

function getAccess(): string | null {
  return typeof window === 'undefined' ? null : localStorage.getItem(ACCESS_KEY)
}
function getRefresh(): string | null {
  return typeof window === 'undefined' ? null : localStorage.getItem(REFRESH_KEY)
}
function storeTokens(access: string, refresh: string) {
  localStorage.setItem(ACCESS_KEY, access)
  localStorage.setItem(REFRESH_KEY, refresh)
}
function clearTokens() {
  localStorage.removeItem(ACCESS_KEY)
  localStorage.removeItem(REFRESH_KEY)
}

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<AuthUser | null>(null)
  const [loading, setLoading] = useState(true)
  // Serialise concurrent refreshes so a burst of 401s triggers only one.
  const refreshing = useRef<Promise<boolean> | null>(null)

  const doRefresh = useCallback(async (): Promise<boolean> => {
    const refresh = getRefresh()
    if (!refresh) return false
    if (!refreshing.current) {
      refreshing.current = (async () => {
        try {
          const r = await fetch('/api/auth/refresh', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ refresh_token: refresh }),
          })
          if (!r.ok) return false
          const t = await r.json()
          storeTokens(t.access_token, t.refresh_token)
          return true
        } catch {
          return false
        } finally {
          refreshing.current = null
        }
      })()
    }
    return refreshing.current
  }, [])

  const apiFetch = useCallback(
    async (input: string, init: RequestInit = {}): Promise<Response> => {
      const withAuth = (token: string | null): RequestInit => ({
        ...init,
        headers: {
          ...(init.headers || {}),
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
      })

      let res = await fetch(input, withAuth(getAccess()))
      if (res.status === 401 && getRefresh()) {
        const ok = await doRefresh()
        if (ok) res = await fetch(input, withAuth(getAccess()))
      }
      return res
    },
    [doRefresh],
  )

  const loadUser = useCallback(async () => {
    if (!getAccess()) {
      setUser(null)
      setLoading(false)
      return
    }
    try {
      const r = await apiFetch('/api/auth/me')
      if (r.ok) {
        setUser(await r.json())
      } else {
        clearTokens()
        setUser(null)
      }
    } catch {
      setUser(null)
    } finally {
      setLoading(false)
    }
  }, [apiFetch])

  useEffect(() => {
    loadUser()
  }, [loadUser])

  const login = useCallback(
    async (email: string, password: string) => {
      const r = await fetch('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email, password }),
      })
      if (!r.ok) {
        const detail = await r.json().catch(() => ({}))
        throw new Error(detail.detail || 'Login failed')
      }
      const t = await r.json()
      storeTokens(t.access_token, t.refresh_token)
      const me = await apiFetch('/api/auth/me')
      if (!me.ok) throw new Error('Could not load account')
      setUser(await me.json())
    },
    [apiFetch],
  )

  const logout = useCallback(() => {
    clearTokens()
    setUser(null)
  }, [])

  const value: AuthContextValue = {
    user,
    loading,
    isAdmin: user?.role === 'admin' && user.is_active,
    login,
    logout,
    apiFetch,
  }
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext)
  if (!ctx) throw new Error('useAuth must be used within <AuthProvider>')
  return ctx
}
