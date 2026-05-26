import { useData } from "../hooks/useData";
import { Spinner, ErrorBox, DashboardHeader } from "../components/PageShell";
import StatCard from "../components/StatCard";
import MonthlyBarChart from "../charts/MonthlyBarChart";
import DonutChart from "../charts/DonutChart";
import HorizontalBarChart from "../charts/HorizontalBarChart";
import IncidentTable from "../charts/IncidentTable";
import {
  groupByMonth,
  groupByDivision,
  groupByDistrict,
  sumMetric,
} from "../utils/dataHelpers";

const TYPE_COLORS: Record<string, string> = {
  accident: "#F59E0B",
  crime: "#EF4444",
  disaster: "#3B82F6",
  crop_report: "#10B981",
};

export default function Overview() {
  const { events, metrics, loading, error } = useData();

  if (loading) return <Spinner />;
  if (error) return <ErrorBox message={error.message} />;

  const totalDeaths =
    sumMetric(events, metrics, "deaths") +
    sumMetric(events, metrics, "fatalities");
  const totalInjured = sumMetric(events, metrics, "injured");
  const totalArrested = sumMetric(events, metrics, "arrested");

  const monthlyData = groupByMonth(events).map((d) => ({
    month: d.month,
    value: d.count,
  }));

  const byType = ["accident", "crime", "disaster", "crop_report"].map(
    (type) => ({
      name: type.replace("_", " "),
      value: events.filter((e) => e.event_type === type).length,
    })
  );

  const byDivision = groupByDivision(events).map((d) => ({
    label: d.division,
    value: d.count,
  }));

  const byDistrict = groupByDistrict(events, 10).map((d) => ({
    label: d.district,
    value: d.count,
  }));

  return (
    <div className="mx-auto max-w-screen-2xl p-4 md:p-6 2xl:p-10">
      <DashboardHeader
        icon="📰"
        title="NewsIntel Overview"
        subtitle="All extracted events across Bangladesh"
        count={events.length}
        color="linear-gradient(135deg, #465FFF, #8B5CF6)"
      />

      <div className="mb-6 grid grid-cols-2 gap-4 sm:grid-cols-4">
        <StatCard
          title="Total Events"
          value={events.length}
          color="#465FFF"
          icon="📊"
        />
        <StatCard
          title="Deaths / Fatalities"
          value={totalDeaths}
          color="#EF4444"
          icon="💀"
        />
        <StatCard
          title="Injured"
          value={totalInjured}
          color="#F59E0B"
          icon="🏥"
        />
        <StatCard
          title="Arrested"
          value={totalArrested}
          color="#10B981"
          icon="🚔"
        />
      </div>

      <div className="mb-6 grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <MonthlyBarChart
            data={monthlyData}
            color="#465FFF"
            title="Events by Month"
            label="Events"
          />
        </div>
        <DonutChart
          data={byType}
          title="Events by Type"
          colors={Object.values(TYPE_COLORS)}
        />
      </div>

      <div className="mb-6 grid grid-cols-1 gap-4 lg:grid-cols-2">
        <HorizontalBarChart
          data={byDivision}
          color="#465FFF"
          title="Events by Division"
        />
        <HorizontalBarChart
          data={byDistrict}
          color="#8B5CF6"
          title="Top 10 Districts"
        />
      </div>

      <IncidentTable events={events} showType={true} />
    </div>
  );
}
