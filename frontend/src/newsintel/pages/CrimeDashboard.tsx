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

export default function CrimeDashboard() {
  const { events, metrics, loading, error } = useData();

  if (loading) return <Spinner color="#EF4444" />;
  if (error) return <ErrorBox message={error.message} />;

  const crimes = filterByType(events, "crime");

  const arrested = sumMetric(crimes, metrics, "arrested");
  const victims = sumMetric(crimes, metrics, "victims");
  const fatalities = sumMetric(crimes, metrics, "fatalities");

  const monthlyCount = groupByMonth(crimes).map((d) => ({
    month: d.month,
    value: d.count,
  }));

  const monthlyArrests = metricByMonth(crimes, metrics, "arrested");

  const subtypeData = groupBySubtype(crimes);

  const byDistrict = groupByDistrict(crimes, 10).map((d) => ({
    label: d.district,
    value: d.count,
  }));

  const arrestsByDistrict = metricByDistrict(crimes, metrics, "arrested").map(
    (d) => ({ label: d.district, value: d.value })
  );

  return (
    <div className="mx-auto max-w-screen-2xl p-4 md:p-6 2xl:p-10">
      <DashboardHeader
        icon="🚔"
        title="Crime Dashboard"
        subtitle="Criminal incidents, arrests, and law enforcement events"
        count={crimes.length}
        color="#EF4444"
      />

      <div className="mb-6 grid grid-cols-2 gap-4 sm:grid-cols-4">
        <StatCard
          title="Total Incidents"
          value={crimes.length}
          color="#EF4444"
          icon="🚔"
        />
        <StatCard
          title="Arrested"
          value={arrested}
          color="#F97316"
          icon="⛓️"
        />
        <StatCard
          title="Victims"
          value={victims}
          color="#8B5CF6"
          icon="🧑"
        />
        <StatCard
          title="Fatalities"
          value={fatalities}
          color="#6B7280"
          icon="💀"
        />
      </div>

      <div className="mb-6 grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <MonthlyBarChart
            data={monthlyCount}
            color="#EF4444"
            title="Crime Incidents by Month"
            label="Incidents"
          />
        </div>
        <DonutChart
          data={subtypeData}
          title="Crime Types"
          colors={["#EF4444", "#F97316", "#8B5CF6", "#F59E0B", "#6B7280"]}
        />
      </div>

      <div className="mb-6 grid grid-cols-1 gap-4 lg:grid-cols-2">
        <LineAreaChart
          data={monthlyArrests}
          color="#EF4444"
          title="Monthly Arrests Trend"
          label="Arrests"
        />
        <HorizontalBarChart
          data={byDistrict}
          color="#EF4444"
          title="Top 10 Districts by Incidents"
        />
      </div>

      <div className="mb-6">
        <HorizontalBarChart
          data={arrestsByDistrict}
          color="#F97316"
          title="Top Districts by Arrests"
        />
      </div>

      <IncidentTable events={crimes} />
    </div>
  );
}
