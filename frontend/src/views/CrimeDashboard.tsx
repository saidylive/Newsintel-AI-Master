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

const COLOR = '#EF4444'

export default function CrimeDashboard() {
  const { events, metrics, loading, error } = useEvents()

  if (loading) return <Spinner color={COLOR} />
  if (error) return <ErrorBox message={error.message} />

  const crimes = filterByType(events, 'crime')

  const arrested = sumMetric(crimes, metrics, 'arrested_count')
  const victims = sumMetric(crimes, metrics, 'victim_count')
  const fatalities = sumMetric(crimes, metrics, 'death_count')

  const monthlyCount = groupByMonth(crimes).map((d) => ({
    month: d.month,
    value: d.count,
  }))

  const monthlyArrests = metricByMonth(crimes, metrics, 'arrested_count')

  const subtypeData = groupBySubtype(crimes)

  const byDistrict = groupByDistrict(crimes, 10).map((d) => ({
    label: d.district,
    value: d.count,
  }))

  const arrestsByDistrict = metricByDistrict(crimes, metrics, 'arrested_count').map(
    (d) => ({ label: d.district, value: d.value })
  )

  return (
    <div className="space-y-6">
      <DashboardHeader
        icon="🔴"
        title="Crime Dashboard"
        subtitle="Criminal incidents, arrests, and law enforcement events"
        count={crimes.length}
        color={COLOR}
      />

      <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
        <StatCard title="Total Incidents" value={crimes.length} color={COLOR} icon="🔴" />
        <StatCard title="Arrested" value={arrested} color="#F97316" icon="⛓️" />
        <StatCard title="Victims" value={victims} color="#8B5CF6" icon="🧑" />
        <StatCard title="Fatalities" value={fatalities} color="#6B7280" icon="💀" />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <BarChart data={monthlyCount} color={COLOR} title="Crime Incidents by Month" label="Incidents" />
        </div>
        <DonutChart
          data={subtypeData}
          title="Crime Types"
          colors={[COLOR, '#F97316', '#8B5CF6', '#F59E0B', '#6B7280']}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <AreaChart data={monthlyArrests} color={COLOR} title="Monthly Arrests Trend" label="Arrests" />
        <HorizontalBarChart data={byDistrict} color={COLOR} title="Top 10 Districts by Incidents" />
      </div>

      <HorizontalBarChart data={arrestsByDistrict} color="#F97316" title="Top Districts by Arrests" />

      <IncidentTable events={crimes} />
    </div>
  )
}
