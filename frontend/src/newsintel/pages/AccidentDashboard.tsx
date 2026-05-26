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

export default function AccidentDashboard() {
  const { events, metrics, loading, error } = useData();

  if (loading) return <Spinner color="#F59E0B" />;
  if (error) return <ErrorBox message={error.message} />;

  const accidents = filterByType(events, "accident");

  const deaths = sumMetric(accidents, metrics, "deaths");
  const injured = sumMetric(accidents, metrics, "injured");
  const vehicles = sumMetric(accidents, metrics, "vehicles_involved");

  const monthlyCount = groupByMonth(accidents).map((d) => ({
    month: d.month,
    value: d.count,
  }));

  const monthlyDeaths = metricByMonth(accidents, metrics, "deaths");

  const subtypeData = groupBySubtype(accidents);

  const byDistrict = groupByDistrict(accidents, 10).map((d) => ({
    label: d.district,
    value: d.count,
  }));

  const deathsByDistrict = metricByDistrict(accidents, metrics, "deaths").map(
    (d) => ({ label: d.district, value: d.value })
  );

  return (
    <div className="mx-auto max-w-screen-2xl p-4 md:p-6 2xl:p-10">
      <DashboardHeader
        icon="🚗"
        title="Accident Dashboard"
        subtitle="Road accidents, fires, and transport incidents"
        count={accidents.length}
        color="#F59E0B"
      />

      <div className="mb-6 grid grid-cols-2 gap-4 sm:grid-cols-4">
        <StatCard
          title="Total Accidents"
          value={accidents.length}
          color="#F59E0B"
          icon="🚗"
        />
        <StatCard
          title="Deaths"
          value={deaths}
          color="#EF4444"
          icon="💀"
        />
        <StatCard
          title="Injured"
          value={injured}
          color="#F97316"
          icon="🏥"
        />
        <StatCard
          title="Vehicles Involved"
          value={vehicles}
          color="#8B5CF6"
          icon="🚌"
        />
      </div>

      <div className="mb-6 grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <MonthlyBarChart
            data={monthlyCount}
            color="#F59E0B"
            title="Accidents by Month"
            label="Accidents"
          />
        </div>
        <DonutChart
          data={subtypeData}
          title="Accident Types"
          colors={["#F59E0B", "#F97316", "#EF4444", "#8B5CF6", "#6B7280"]}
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
          color="#F59E0B"
          title="Top 10 Districts by Accidents"
        />
      </div>

      <div className="mb-6">
        <HorizontalBarChart
          data={deathsByDistrict}
          color="#EF4444"
          title="Top Districts by Deaths"
        />
      </div>

      <IncidentTable events={accidents} />
    </div>
  );
}
