'use client'
import { useEvents } from '../hooks/useEvents'
import Spinner from '../components/ui/Spinner'
import ErrorBox from '../components/ui/ErrorBox'
import DashboardHeader from '../components/ui/DashboardHeader'
import StatCard from '../components/ui/StatCard'
import BarChart from '../charts/BarChart'
import DonutChart from '../charts/DonutChart'
import HorizontalBarChart from '../charts/HorizontalBarChart'
import IncidentTable from '../charts/IncidentTable'
import {
  groupByMonth,
  groupByDivision,
  groupByDistrict,
  sumMetricGuarded,
} from '../utils/dataHelpers'
import { TYPE_CONFIG, BRAND_COLOR } from '../constants/theme'

export default function Overview() {
  const { events, metrics, loading, error } = useEvents()

  if (loading) return <Spinner />
  if (error) return <ErrorBox message={error.message} />

  const deaths = sumMetricGuarded(events, metrics, 'death_count')
  const injured = sumMetricGuarded(events, metrics, 'injury_count')
  const arrested = sumMetricGuarded(events, metrics, 'arrested_count')
  const totalDeaths = deaths.total
  const totalInjured = injured.total
  const totalArrested = arrested.total
  const outliersExcluded = deaths.excluded + injured.excluded + arrested.excluded

  const monthlyData = groupByMonth(events).map((d) => ({
    month: d.month,
    value: d.count,
  }))

  const byType = ['accident', 'crime', 'disaster', 'crop_report'].map(
    (type) => ({
      name: type.replace('_', ' '),
      value: events.filter((e) => e.event_type === type).length,
    })
  )

  const byDivision = groupByDivision(events).map((d) => ({
    label: d.division,
    value: d.count,
  }))

  const byDistrict = groupByDistrict(events, 10).map((d) => ({
    label: d.district,
    value: d.count,
  }))

  return (
    <div className="space-y-6">
      <DashboardHeader
        icon="📰"
        title="NewsIntel Overview"
        subtitle="All extracted events across Bangladesh"
        count={events.length}
        color={BRAND_COLOR}
      />

      <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
        <StatCard title="Total Events" value={events.length} color={BRAND_COLOR} icon="📊" />
        <StatCard title="Deaths / Fatalities" value={totalDeaths} color="#EF4444" icon="💀" />
        <StatCard title="Injured" value={totalInjured} color="#F59E0B" icon="🏥" />
        <StatCard title="Arrested" value={totalArrested} color="#10B981" icon="🚔" />
      </div>

      {outliersExcluded > 0 && (
        <p className="-mt-3 text-[11px] text-gray-400">
          Casualty totals exclude {outliersExcluded.toLocaleString()} implausible
          per-incident values (number-extraction outliers &gt; 1,000). The number
          channel is the pipeline&rsquo;s least reliable signal — see the model
          evaluation notes.
        </p>
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <BarChart data={monthlyData} color={BRAND_COLOR} title="Events by Month" label="Events" />
        </div>
        <DonutChart
          data={byType}
          title="Events by Type"
          colors={Object.values(TYPE_CONFIG).map((c) => c.color)}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <HorizontalBarChart data={byDivision} color={BRAND_COLOR} title="Events by Division" />
        <HorizontalBarChart data={byDistrict} color="#8B5CF6" title="Top 10 Districts" />
      </div>

      <IncidentTable events={events} showType={true} />
    </div>
  )
}
