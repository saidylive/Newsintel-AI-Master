import { useData } from "../hooks/useData";
import { Spinner, ErrorBox, DashboardHeader } from "../components/PageShell";
import StatCard from "../components/StatCard";
import MonthlyBarChart from "../charts/MonthlyBarChart";
import DonutChart from "../charts/DonutChart";
import HorizontalBarChart from "../charts/HorizontalBarChart";
import LineAreaChart from "../charts/LineAreaChart";
import IncidentTable from "../charts/IncidentTable";
import {
  filterByType,
  groupByMonth,
  groupByDistrict,
  groupBySubtype,
  sumMetric,
  metricByDistrict,
  metricByMonth,
} from "../utils/dataHelpers";

export default function DisasterDashboard() {
  const { events, metrics, loading, error } = useData();

  if (loading) return <Spinner color="#3B82F6" />;
  if (error) return <ErrorBox message={error.message} />;

  const disasters = filterByType(events, "disaster");

  const deaths = sumMetric(disasters, metrics, "deaths");
  const displaced = sumMetric(disasters, metrics, "displaced");
  const affected = sumMetric(disasters, metrics, "affected");

  const monthlyCount = groupByMonth(disasters).map((d) => ({
    month: d.month,
    value: d.count,
  }));

  const monthlyDeaths = metricByMonth(disasters, metrics, "deaths");

  const subtypeData = groupBySubtype(disasters);

  const byDistrict = groupByDistrict(disasters, 10).map((d) => ({
    label: d.district,
    value: d.count,
  }));

  const displacedByDistrict = metricByDistrict(
    disasters,
    metrics,
    "displaced"
  ).map((d) => ({ label: d.district, value: d.value }));

  return (
    <div className="mx-auto max-w-screen-2xl p-4 md:p-6 2xl:p-10">
      <DashboardHeader
        icon="🌊"
        title="Disaster Dashboard"
        subtitle="Floods, cyclones, earthquakes, and natural calamities"
        count={disasters.length}
        color="#3B82F6"
      />

      <div className="mb-6 grid grid-cols-2 gap-4 sm:grid-cols-4">
        <StatCard
          title="Total Disasters"
          value={disasters.length}
          color="#3B82F6"
          icon="🌊"
        />
        <StatCard
          title="Deaths"
          value={deaths}
          color="#EF4444"
          icon="💀"
        />
        <StatCard
          title="Displaced"
          value={displaced}
          color="#F59E0B"
          icon="🏚️"
        />
        <StatCard
          title="Affected"
          value={affected}
          color="#8B5CF6"
          icon="👥"
        />
      </div>

      <div className="mb-6 grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <MonthlyBarChart
            data={monthlyCount}
            color="#3B82F6"
            title="Disasters by Month"
            label="Disasters"
          />
        </div>
        <DonutChart
          data={subtypeData}
          title="Disaster Types"
          colors={["#3B82F6", "#06B6D4", "#8B5CF6", "#F59E0B", "#EF4444", "#6B7280"]}
        />
      </div>

      <div className="mb-6 grid grid-cols-1 gap-4 lg:grid-cols-2">
        <LineAreaChart
          data={monthlyDeaths}
          color="#EF4444"
          title="Monthly Deaths Trend"
          label="Deaths"
        />
        <HorizontalBarChart
          data={byDistrict}
          color="#3B82F6"
          title="Top 10 Districts by Disasters"
        />
      </div>

      <div className="mb-6">
        <HorizontalBarChart
          data={displacedByDistrict}
          color="#F59E0B"
          title="Top Districts by Displaced People"
        />
      </div>

      <IncidentTable events={disasters} />
    </div>
  );
}
