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
  metricByDistrict,
  metricByMonth,
} from '../utils/dataHelpers'

const COLOR = '#3B82F6'

export default function DisasterDashboard() {
  const { events, metrics, loading, error } = useEvents()

  if (loading) return <Spinner color={COLOR} />
  if (error) return <ErrorBox message={error.message} />

  const disasters = filterByType(events, 'disaster')

  const deaths = sumMetric(disasters, metrics, 'death_count')
  const displaced = sumMetric(disasters, metrics, 'displaced_count')
  const affected = sumMetric(disasters, metrics, 'affected_count')

  const monthlyCount = groupByMonth(disasters).map((d) => ({
    month: d.month,
    value: d.count,
  }))

  const monthlyDeaths = metricByMonth(disasters, metrics, 'death_count')

  const subtypeData = groupBySubtype(disasters)

  const byDistrict = groupByDistrict(disasters, 10).map((d) => ({
    label: d.district,
    value: d.count,
  }))

  const displacedByDistrict = metricByDistrict(disasters, metrics, 'displaced_count').map(
    (d) => ({ label: d.district, value: d.value })
  )

  return (
    <div className="space-y-6">
      <DashboardHeader
        icon="🌊"
        title="Disaster Dashboard"
        subtitle="Floods, cyclones, earthquakes, and natural calamities"
        count={disasters.length}
        color={COLOR}
      />

      <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
        <StatCard title="Total Disasters" value={disasters.length} color={COLOR} icon="🌊" />
        <StatCard title="Deaths" value={deaths} color="#EF4444" icon="💀" />
        <StatCard title="Displaced" value={displaced} color="#F59E0B" icon="🏚️" />
        <StatCard title="Affected" value={affected} color="#8B5CF6" icon="👥" />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <BarChart data={monthlyCount} color={COLOR} title="Disasters by Month" label="Disasters" />
        </div>
        <DonutChart
          data={subtypeData}
          title="Disaster Types"
          colors={[COLOR, '#06B6D4', '#8B5CF6', '#F59E0B', '#EF4444', '#6B7280']}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <AreaChart data={monthlyDeaths} color="#EF4444" title="Monthly Deaths Trend" label="Deaths" />
        <HorizontalBarChart data={byDistrict} color={COLOR} title="Top 10 Districts by Disasters" />
      </div>

      <HorizontalBarChart
        data={displacedByDistrict}
        color="#F59E0B"
        title="Top Districts by Displaced People"
      />

      <IncidentTable events={disasters} />
    </div>
  )
}
