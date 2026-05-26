'use client'
import { useEvents } from '../hooks/useEvents'
import Spinner from '../components/ui/Spinner'
import ErrorBox from '../components/ui/ErrorBox'
import DashboardHeader from '../components/ui/DashboardHeader'
import StatCard from '../components/ui/StatCard'
import BarChart from '../charts/BarChart'
import DonutChart from '../charts/DonutChart'
import HorizontalBarChart from '../charts/HorizontalBarChart'
import AreaChart from '../charts/AreaChart'
import IncidentTable from '../charts/IncidentTable'
import {
  filterByType,
  groupByMonth,
  groupByDistrict,
  groupBySubtype,
  sumMetric,
  metricByMonth,
} from '../utils/dataHelpers'
import type { NewsEvent, EventMetric } from '../types'

const COLOR = '#10B981'

const CROP_COLORS = [
  '#10B981',
  '#34D399',
  '#F59E0B',
  '#FBBF24',
  '#6EE7B7',
  '#A7F3D0',
  '#D1FAE5',
]

function countWithMetric(
  events: NewsEvent[],
  metrics: EventMetric[],
  metricName: string
): number {
  const ids = new Set(events.map((e) => e.incident_id))
  const matched = new Set(
    metrics
      .filter((m) => ids.has(m.incident_id) && m.metric_name === metricName && m.value)
      .map((m) => m.incident_id)
  )
  return matched.size
}

function countUnique(events: NewsEvent[], field: keyof NewsEvent): number {
  return new Set(events.map((e) => e[field]).filter(Boolean)).size
}

export default function CropDashboard() {
  const { events, metrics, loading, error } = useEvents()

  if (loading) return <Spinner color={COLOR} />
  if (error) return <ErrorBox message={error.message} />

  const crops = filterByType(events, 'crop_report')

  const totalAreaHa = sumMetric(crops, metrics, 'area_hectares')
  const reportsWithYield = countWithMetric(crops, metrics, 'yield_value')
  const uniqueCrops = countUnique(crops, 'subtype')

  const monthlyCount = groupByMonth(crops).map((d) => ({
    month: d.month,
    value: d.count,
  }))

  const monthlyArea = metricByMonth(crops, metrics, 'area_hectares')

  const cropTypeData = groupBySubtype(crops)

  const byDistrict = groupByDistrict(crops, 10).map((d) => ({
    label: d.district,
    value: d.count,
  }))

  return (
    <div className="space-y-6">
      <DashboardHeader
        icon="🌾"
        title="Crop Production"
        subtitle="Agricultural reports, harvest data, and crop damage incidents"
        count={crops.length}
        color={COLOR}
      />

      <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
        <StatCard title="Total Reports" value={crops.length} color={COLOR} icon="🌾" />
        <StatCard title="Area Affected (ha)" value={Math.round(totalAreaHa)} color="#F59E0B" icon="🗺️" />
        <StatCard title="Reports with Yield" value={reportsWithYield} color="#3B82F6" icon="📊" />
        <StatCard title="Crop Types" value={uniqueCrops} color="#8B5CF6" icon="🌱" />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <BarChart data={monthlyCount} color={COLOR} title="Reports by Month" label="Reports" />
        </div>
        <DonutChart data={cropTypeData} title="Crop Types" colors={CROP_COLORS} />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <AreaChart
          data={monthlyArea}
          color="#F59E0B"
          title="Area Affected by Month (hectares)"
          label="Hectares"
        />
        <HorizontalBarChart data={byDistrict} color={COLOR} title="Top 10 Districts by Reports" />
      </div>

      <IncidentTable events={crops} />
    </div>
  )
}
