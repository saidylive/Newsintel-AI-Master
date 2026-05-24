import StatCard from '../components/StatCard'
import TimelineBarChart from '../charts/TimelineBarChart'
import SubtypePieChart from '../charts/SubtypePieChart'
import HorizontalBarChart from '../charts/HorizontalBarChart'
import MetricsLineChart from '../charts/MetricsLineChart'
import IncidentTable from '../charts/IncidentTable'
import {
  filterByType, groupByMonth, groupBySubtype, groupByDistrict,
  sumMetric, metricByDistrict, metricByMonth,
} from '../utils/dataHelpers'

const COLOR = '#EF4444'

export default function CrimeDashboard({ data }) {
  const { events, metrics, loading, error } = data

  if (loading) return <Spinner />
  if (error) return <ErrorBox error={error} />

  const crimes   = filterByType(events, 'crime')
  const suspects = Math.round(sumMetric(crimes, metrics, 'suspect_count'))
  const arrested = Math.round(sumMetric(crimes, metrics, 'arrested_count'))
  const victims  = Math.round(sumMetric(crimes, metrics, 'victim_count'))

  const timeline        = groupByMonth(crimes)
  const subtypes        = groupBySubtype(crimes)
  const byDistrict      = groupByDistrict(crimes, 10)
  const arrestDistrict  = metricByDistrict(crimes, metrics, 'arrested_count', 8)
  const victimTimeline  = metricByMonth(crimes, metrics, 'victim_count')

  return (
    <div>
      <DashboardHeader
        color={COLOR}
        icon="🔴"
        title="Crime Dashboard"
        subtitle="Assault, murder, robbery, kidnapping, and other crimes"
        count={crimes.length}
      />

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-8">
        <StatCard title="Crimes"    value={crimes.length} color={COLOR}     icon="🔴" />
        <StatCard title="Suspects"  value={suspects}      color="#F97316"   icon="🕵️" />
        <StatCard title="Arrested"  value={arrested}      color="#8B5CF6"   icon="⚖️" />
        <StatCard title="Victims"   value={victims}       color="#9CA3AF"   icon="👤" />
      </div>

      <div className="grid grid-cols-2 gap-6 mb-6">
        <TimelineBarChart data={timeline}  color={COLOR}  title="Crimes by Month" />
        <SubtypePieChart  data={subtypes}  title="Crime Type Breakdown" />
      </div>

      <div className="grid grid-cols-2 gap-6 mb-6">
        <MetricsLineChart
          data={victimTimeline}
          color="#F97316"
          title="Victims Over Time"
          label="Victims"
        />
        <HorizontalBarChart
          data={arrestDistrict}
          color="#8B5CF6"
          title="Arrests by District"
          dataKey="value"
        />
      </div>

      <div className="grid grid-cols-2 gap-6 mb-8">
        <HorizontalBarChart
          data={byDistrict}
          color={COLOR}
          title="Crimes by District"
        />
      </div>

      <h2 className="text-sm font-semibold text-gray-700 mb-3">Crime Incidents</h2>
      <IncidentTable events={crimes} />
    </div>
  )
}

function DashboardHeader({ color, icon, title, subtitle, count }) {
  return (
    <div className="mb-8 flex items-center gap-4">
      <div className="w-1 h-12 rounded-full flex-shrink-0" style={{ background: color }} />
      <div>
        <div className="flex items-center gap-2">
          <span className="text-2xl">{icon}</span>
          <h1 className="text-2xl font-bold text-gray-900">{title}</h1>
          <span className="ml-2 text-xs bg-gray-100 text-gray-500 px-2 py-0.5 rounded-full font-medium">
            {count} incidents
          </span>
        </div>
        <p className="text-gray-500 text-sm mt-0.5">{subtitle}</p>
      </div>
    </div>
  )
}

function Spinner() {
  return (
    <div className="flex items-center justify-center h-64">
      <div className="w-8 h-8 border-2 border-red-400 border-t-transparent rounded-full animate-spin" />
    </div>
  )
}

function ErrorBox({ error }) {
  return (
    <div className="bg-red-50 border border-red-200 rounded-xl p-6 text-red-700 text-sm">
      {error.message}
    </div>
  )
}
