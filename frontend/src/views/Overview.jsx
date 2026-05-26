import StatCard from '../components/StatCard'
import TimelineBarChart from '../charts/TimelineBarChart'
import SubtypePieChart from '../charts/SubtypePieChart'
import HorizontalBarChart from '../charts/HorizontalBarChart'
import IncidentTable from '../charts/IncidentTable'
import {
  groupByMonth, groupByDistrict, groupByDivision, sumMetric,
} from '../utils/dataHelpers'

const TYPE_COLORS = {
  accident: '#F59E0B',
  crime: '#EF4444',
  disaster: '#3B82F6',
  crop_report: '#10B981',
}

export default function Overview({ data }) {
  const { events, metrics, loading, error } = data

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="text-center">
          <div className="w-8 h-8 border-2 border-indigo-500 border-t-transparent rounded-full animate-spin mx-auto mb-3" />
          <p className="text-gray-400 text-sm">Loading staging data…</p>
        </div>
      </div>
    )
  }

  if (error) {
    return (
      <div className="bg-red-50 border border-red-200 rounded-xl p-6 text-red-700">
        <p className="font-semibold">Failed to load data</p>
        <p className="text-sm mt-1">{error.message}</p>
        <p className="text-xs mt-2 text-red-500">Make sure the backend is running at localhost:8000</p>
      </div>
    )
  }

  const totalDeaths = Math.round(sumMetric(events, metrics, 'death_count'))
  const totalInjuries = Math.round(sumMetric(events, metrics, 'injury_count'))
  const totalArrests = Math.round(sumMetric(events, metrics, 'arrested_count'))

  const typeBreakdown = Object.entries(
    events.reduce((acc, e) => { acc[e.event_type] = (acc[e.event_type] || 0) + 1; return acc }, {})
  )
    .sort(([, a], [, b]) => b - a)
    .map(([name, value]) => ({ name, value }))

  const timeline = groupByMonth(events)
  const byDivision = groupByDivision(events)
  const byDistrict = groupByDistrict(events, 10)

  return (
    <div>
      <div className="mb-8">
        <h1 className="text-2xl font-bold text-gray-900">Overview</h1>
        <p className="text-gray-500 text-sm mt-1">
          {events.length} events extracted from staging pipeline across all categories
        </p>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-8">
        <StatCard title="Total Events" value={events.length} color="#6366F1" icon="📋" />
        <StatCard title="Deaths" value={totalDeaths} color="#EF4444" icon="💀" />
        <StatCard title="Injuries" value={totalInjuries} color="#F59E0B" icon="🏥" />
        <StatCard title="Arrests" value={totalArrests} color="#8B5CF6" icon="⚖️" />
      </div>

      <div className="grid grid-cols-2 gap-6 mb-6">
        <TimelineBarChart data={timeline} color="#6366F1" title="Events by Month" />
        <SubtypePieChart data={typeBreakdown} title="Events by Category" />
      </div>

      <div className="grid grid-cols-2 gap-6 mb-6">
        <HorizontalBarChart
          data={byDivision}
          color="#6366F1"
          title="Events by Division"
          labelKey="division"
        />
        <HorizontalBarChart
          data={byDistrict}
          color="#818CF8"
          title="Top Districts"
          labelKey="district"
        />
      </div>

      <div>
        <h2 className="text-sm font-semibold text-gray-700 mb-3">All Incidents</h2>
        <IncidentTable events={events} showType />
      </div>
    </div>
  )
}
