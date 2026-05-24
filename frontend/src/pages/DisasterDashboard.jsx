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

const COLOR = '#3B82F6'

export default function DisasterDashboard({ data }) {
  const { events, metrics, loading, error } = data

  if (loading) return <Spinner />
  if (error) return <ErrorBox error={error} />

  const disasters  = filterByType(events, 'disaster')
  const deaths     = Math.round(sumMetric(disasters, metrics, 'death_count'))
  const affected   = Math.round(sumMetric(disasters, metrics, 'affected_count'))
  const displaced  = Math.round(sumMetric(disasters, metrics, 'displaced_count'))

  const timeline        = groupByMonth(disasters)
  const subtypes        = groupBySubtype(disasters)
  const byDistrict      = groupByDistrict(disasters, 10)
  const deathDistrict   = metricByDistrict(disasters, metrics, 'death_count', 8)
  const deathTimeline   = metricByMonth(disasters, metrics, 'death_count')

  return (
    <div>
      <DashboardHeader
        color={COLOR}
        icon="🌊"
        title="Disaster Dashboard"
        subtitle="Flood, fire, storm, cyclone, landslide, and earthquake events"
        count={disasters.length}
      />

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-8">
        <StatCard title="Disasters"  value={disasters.length} color={COLOR}     icon="🌊" />
        <StatCard title="Deaths"     value={deaths}           color="#EF4444"   icon="💀" />
        <StatCard title="Affected"   value={affected}         color="#F59E0B"   icon="🏚️" />
        <StatCard title="Displaced"  value={displaced}        color="#9CA3AF"   icon="🏕️" />
      </div>

      <div className="grid grid-cols-2 gap-6 mb-6">
        <TimelineBarChart data={timeline}  color={COLOR}  title="Disasters by Month" />
        <SubtypePieChart  data={subtypes}  title="Disaster Type Breakdown" />
      </div>

      <div className="grid grid-cols-2 gap-6 mb-6">
        <MetricsLineChart
          data={deathTimeline}
          color="#EF4444"
          title="Deaths Over Time"
          label="Deaths"
        />
        <HorizontalBarChart
          data={deathDistrict}
          color="#EF4444"
          title="Deaths by District"
          dataKey="value"
        />
      </div>

      <div className="grid grid-cols-2 gap-6 mb-8">
        <HorizontalBarChart
          data={byDistrict}
          color={COLOR}
          title="Disasters by District"
        />
      </div>

      <h2 className="text-sm font-semibold text-gray-700 mb-3">Disaster Incidents</h2>
      <IncidentTable events={disasters} />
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
      <div className="w-8 h-8 border-2 border-blue-400 border-t-transparent rounded-full animate-spin" />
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
