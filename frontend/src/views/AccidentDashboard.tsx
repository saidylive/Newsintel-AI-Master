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

const COLOR = '#F59E0B'

export default function AccidentDashboard() {
  const { events, metrics, loading, error } = useEvents()

  if (loading) return <Spinner color={COLOR} />
  if (error) return <ErrorBox message={error.message} />

  const accidents = filterByType(events, 'accident')

  const deaths = sumMetric(accidents, metrics, 'death_count')
  const injured = sumMetric(accidents, metrics, 'injury_count')
  const vehicles = sumMetric(accidents, metrics, 'vehicle_count')

  const monthlyCount = groupByMonth(accidents).map((d) => ({
    month: d.month,
    value: d.count,
  }))

  const monthlyDeaths = metricByMonth(accidents, metrics, 'death_count')

  const subtypeData = groupBySubtype(accidents)

  const byDistrict = groupByDistrict(accidents, 10).map((d) => ({
    label: d.district,
    value: d.count,
  }))

  const deathsByDistrict = metricByDistrict(accidents, metrics, 'death_count').map(
    (d) => ({ label: d.district, value: d.value })
  )

  return (
    <div className="space-y-6">
      <DashboardHeader
        icon="🚗"
        title="Accident Dashboard"
        subtitle="Road accidents, fires, and transport incidents"
        count={accidents.length}
        color={COLOR}
      />

      <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
        <StatCard title="Total Accidents" value={accidents.length} color={COLOR} icon="🚗" />
        <StatCard title="Deaths" value={deaths} color="#EF4444" icon="💀" />
        <StatCard title="Injured" value={injured} color="#F97316" icon="🏥" />
        <StatCard title="Vehicles Involved" value={vehicles} color="#8B5CF6" icon="🚌" />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <BarChart data={monthlyCount} color={COLOR} title="Accidents by Month" label="Accidents" />
        </div>
        <DonutChart
          data={subtypeData}
          title="Accident Types"
          colors={[COLOR, '#F97316', '#EF4444', '#8B5CF6', '#6B7280']}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <AreaChart data={monthlyDeaths} color="#EF4444" title="Monthly Deaths Trend" label="Deaths" />
        <HorizontalBarChart data={byDistrict} color={COLOR} title="Top 10 Districts by Accidents" />
      </div>

      <HorizontalBarChart data={deathsByDistrict} color="#EF4444" title="Top Districts by Deaths" />

      <IncidentTable events={accidents} />
    </div>
  )
}
