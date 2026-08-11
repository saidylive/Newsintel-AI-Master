'use client'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import dynamic from 'next/dynamic'
import Spinner from '../components/ui/Spinner'
import ErrorBox from '../components/ui/ErrorBox'
import { TYPE_CONFIG, BRAND_COLOR } from '../constants/theme'

// The force graph paints to a canvas and touches `window` on import, so it can
// only load in the browser. next/dynamic returns a plain function component,
// which cannot take a ref — forward one explicitly so `zoomToFit` is reachable.
const ForceGraph2D = dynamic(
  () => import('react-force-graph-2d').then(m => {
    const Inner = m.default
    const Wrapped = (props: any) => <Inner {...props} ref={props.forwardedRef} />
    Wrapped.displayName = 'ForceGraph2DWithRef'
    return Wrapped
  }),
  {
    ssr: false,
    loading: () => <div className="p-8 text-sm text-gray-400">Loading graph…</div>,
  },
)

interface KGNode {
  id: string
  label: string
  type: string
  incident_count: number
  // injected by the force simulation
  x?: number
  y?: number
}
interface KGEdge { source: string | KGNode; target: string | KGNode; weight: number }
interface KGMeta {
  node_count: number
  edge_count: number
  total_nodes: number
  total_incidents: number
  truncated: boolean
  dimensions: string[]
  min_incidents: number
  min_cooccurrence: number
}
interface KGGraph { nodes: KGNode[]; edges: KGEdge[]; meta: KGMeta }

// District/entity hues extend the shared event-type palette.
const NODE_COLORS: Record<string, string> = {
  district: '#8B5CF6',
  division: '#6366F1',
  event_type: BRAND_COLOR,
  event_subtype: '#0EA5E9',
  vehicle: '#F59E0B',
  weapon: '#EF4444',
}
const nodeColor = (t: string) => NODE_COLORS[t] ?? TYPE_CONFIG[t]?.color ?? '#9CA3AF'

const TYPE_OPTIONS = [
  { value: '',            label: 'All types' },
  { value: 'accident',    label: 'Accident' },
  { value: 'crime',       label: 'Crime' },
  { value: 'disaster',    label: 'Disaster' },
  { value: 'crop_report', label: 'Crop Report' },
]

const DIMENSION_OPTIONS = [
  { value: 'district',      label: 'Districts' },
  { value: 'event_type',    label: 'Event types' },
  { value: 'event_subtype', label: 'Subtypes' },
  { value: 'entities',      label: 'Entities (vehicle/weapon)' },
]

export default function KnowledgeGraphView() {
  const [graph, setGraph]     = useState<KGGraph | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError]     = useState<string | null>(null)

  const [eventType, setEventType]   = useState('')
  const [dimensions, setDimensions] = useState<string[]>(['district', 'event_type', 'entities'])
  // Opens on the strong signal only — 150 nodes at the API default is a
  // hairball. The slider walks it back down to the long tail.
  const [minIncidents, setMinIncidents] = useState(12)
  const [selected, setSelected] = useState<KGNode | null>(null)

  const wrapRef = useRef<HTMLDivElement>(null)
  const fgRef   = useRef<any>(null)
  const [width, setWidth] = useState(900)

  // Keep the canvas in step with its container.
  useEffect(() => {
    const el = wrapRef.current
    if (!el) return
    const ro = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width))
    ro.observe(el)
    setWidth(el.clientWidth)
    return () => ro.disconnect()
  }, [])

  useEffect(() => {
    const ctrl = new AbortController()
    const params = new URLSearchParams({
      min_incidents: String(minIncidents),
      // Pairs that co-occur only once or twice are mostly noise and turn the
      // canvas into a hairball; keep the edges that carry signal.
      min_cooccurrence: '6',
      dimensions: dimensions.join(','),
      ...(eventType && { event_type: eventType }),
    })
    setLoading(true)
    setError(null)
    fetch(`/api/kg?${params}`, { signal: ctrl.signal })
      .then(r => { if (!r.ok) throw new Error(`Graph request failed (${r.status})`); return r.json() })
      .then((d: KGGraph) => { setGraph(d); setSelected(null) })
      .catch(e => { if (e.name !== 'AbortError') setError(e.message) })
      .finally(() => { if (!ctrl.signal.aborted) setLoading(false) })
    return () => ctrl.abort()
  }, [eventType, dimensions, minIncidents])

  // react-force-graph mutates the objects it is handed, so pass it a copy —
  // otherwise a re-render feeds back already-linked node references.
  const data = useMemo(() => ({
    nodes: (graph?.nodes ?? []).map(n => ({ ...n })),
    links: (graph?.edges ?? []).map(e => ({ ...e })),
  }), [graph])

  const maxCount = useMemo(
    () => Math.max(1, ...(graph?.nodes ?? []).map(n => n.incident_count)),
    [graph],
  )
  const maxWeight = useMemo(
    () => Math.max(1, ...(graph?.edges ?? []).map(e => e.weight)),
    [graph],
  )

  // The default charge leaves a few hundred nodes in a tight ball; a stronger
  // repulsion (and link distance scaled by edge weight) opens it up.
  useEffect(() => {
    const fg = fgRef.current
    if (!fg || !graph) return
    fg.d3Force('charge')?.strength(-120).distanceMax(400)
    fg.d3Force('link')?.distance((l: any) => 30 + 70 * (1 - l.weight / maxWeight))
    fg.d3ReheatSimulation?.()
  }, [graph, maxWeight])

  const toggleDimension = (v: string) =>
    setDimensions(prev => (prev.includes(v) ? prev.filter(d => d !== v) : [...prev, v]))

  const drawNode = useCallback((node: any, ctx: CanvasRenderingContext2D, scale: number) => {
    const r = 3 + 9 * Math.sqrt(node.incident_count / maxCount)
    ctx.beginPath()
    ctx.arc(node.x, node.y, r, 0, 2 * Math.PI)
    ctx.fillStyle = nodeColor(node.type)
    ctx.fill()
    if (selected?.id === node.id) {
      ctx.strokeStyle = '#111827'
      ctx.lineWidth = 2 / scale
      ctx.stroke()
    }
    // Label only the big nodes when zoomed out, so the canvas stays readable.
    if (scale > 1.4 || r > 7) {
      const fontSize = Math.max(9, 11 / scale)
      ctx.font = `${fontSize}px Outfit, sans-serif`
      ctx.fillStyle = '#374151'
      ctx.textAlign = 'center'
      ctx.textBaseline = 'top'
      ctx.fillText(node.label, node.x, node.y + r + 1)
    }
  }, [maxCount, selected])

  const legendTypes = useMemo(
    () => Array.from(new Set((graph?.nodes ?? []).map(n => n.type))),
    [graph],
  )

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold text-gray-800">Knowledge Graph</h1>
        <p className="text-sm text-gray-500">
          Districts, event types and entities linked when they co-occur in the same incident.
          Node size is incident count; edge thickness is how often the pair co-occurs.
        </p>
      </div>

      {/* ── Controls ─────────────────────────────────────────────────── */}
      <div className="flex flex-wrap items-center gap-4 rounded-xl border border-gray-200 bg-white p-4">
        <label className="flex items-center gap-2 text-sm">
          <span className="text-gray-500">Event type</span>
          <select
            value={eventType}
            onChange={e => setEventType(e.target.value)}
            className="rounded-lg border border-gray-200 px-2 py-1 text-sm"
          >
            {TYPE_OPTIONS.map(o => <option key={o.value} value={o.value}>{o.label}</option>)}
          </select>
        </label>

        <div className="flex items-center gap-2 text-sm">
          <span className="text-gray-500">Show</span>
          {DIMENSION_OPTIONS.map(o => (
            <button
              key={o.value}
              onClick={() => toggleDimension(o.value)}
              className="rounded-full px-3 py-1 text-xs font-semibold transition"
              style={dimensions.includes(o.value)
                ? { background: BRAND_COLOR + '18', color: BRAND_COLOR }
                : { background: '#F3F4F6', color: '#9CA3AF' }}
            >
              {o.label}
            </button>
          ))}
        </div>

        <label className="flex items-center gap-2 text-sm">
          <span className="text-gray-500">Min incidents</span>
          <input
            type="range" min={1} max={25} value={minIncidents}
            onChange={e => setMinIncidents(Number(e.target.value))}
            className="w-32"
          />
          <span className="w-6 font-semibold text-gray-700">{minIncidents}</span>
        </label>

        <button
          onClick={() => fgRef.current?.zoomToFit(400, 40)}
          className="ml-auto rounded-lg border border-gray-200 px-3 py-1 text-xs font-semibold text-gray-600 hover:bg-gray-50"
        >
          Fit to view
        </button>
      </div>

      {error && <ErrorBox message={error} />}

      <div className="relative overflow-hidden rounded-xl border border-gray-200 bg-white">
        {loading && (
          <div className="absolute inset-0 z-10 flex items-center justify-center bg-white/70">
            <Spinner />
          </div>
        )}

        {/* Legend */}
        {legendTypes.length > 0 && (
          <div className="absolute left-4 top-4 z-10 flex flex-wrap gap-3 rounded-lg bg-white/90 px-3 py-2 text-xs shadow-sm">
            {legendTypes.map(t => (
              <span key={t} className="flex items-center gap-1.5 text-gray-600">
                <span className="h-2.5 w-2.5 rounded-full" style={{ background: nodeColor(t) }} />
                {t.replace('_', ' ')}
              </span>
            ))}
          </div>
        )}

        {/* Selected-node inspector */}
        {selected && (
          <div className="absolute right-4 top-4 z-10 w-56 rounded-lg bg-white/95 p-3 text-xs shadow-md">
            <div className="flex items-start justify-between gap-2">
              <span className="font-semibold text-gray-800">{selected.label}</span>
              <button onClick={() => setSelected(null)} className="text-gray-400 hover:text-gray-600">✕</button>
            </div>
            <div className="mt-1 flex items-center gap-1.5 text-gray-500">
              <span className="h-2 w-2 rounded-full" style={{ background: nodeColor(selected.type) }} />
              {selected.type.replace('_', ' ')}
            </div>
            <div className="mt-2 text-gray-600">
              <span className="text-lg font-semibold text-gray-800">
                {selected.incident_count.toLocaleString()}
              </span>{' '}
              incidents
            </div>
          </div>
        )}

        <div ref={wrapRef} className="h-[600px] w-full">
          {/* `ssr: false` already keeps this client-only; a `typeof window`
              guard here would change the markup between server and client and
              trip React hydration. */}
          <ForceGraph2D
              forwardedRef={fgRef}
              graphData={data}
              width={width}
              height={600}
              backgroundColor="#FFFFFF"
              nodeCanvasObject={drawNode}
              nodePointerAreaPaint={(node: any, color: string, ctx: CanvasRenderingContext2D) => {
                ctx.fillStyle = color
                ctx.beginPath()
                ctx.arc(node.x, node.y, 3 + 9 * Math.sqrt(node.incident_count / maxCount), 0, 2 * Math.PI)
                ctx.fill()
              }}
              nodeLabel={(n: any) => `${n.label} — ${n.incident_count.toLocaleString()} incidents`}
              linkColor={() => '#D1D5DB'}
              linkWidth={(l: any) => 0.4 + 3 * (l.weight / maxWeight)}
              linkLabel={(l: any) => `${l.weight.toLocaleString()} shared incidents`}
              onNodeClick={(n: any) => setSelected(n as KGNode)}
              onBackgroundClick={() => setSelected(null)}
              cooldownTicks={200}
              d3VelocityDecay={0.3}
              onEngineStop={() => fgRef.current?.zoomToFit(400, 60)}
            />
        </div>
      </div>

      {graph && (
        <p className="text-xs text-gray-400">
          {graph.meta.node_count.toLocaleString()} nodes · {graph.meta.edge_count.toLocaleString()} edges
          {' '}from {graph.meta.total_incidents.toLocaleString()} incidents
          {graph.meta.truncated && ' · truncated to the busiest nodes — raise “min incidents” to narrow'}
        </p>
      )}
    </div>
  )
}
