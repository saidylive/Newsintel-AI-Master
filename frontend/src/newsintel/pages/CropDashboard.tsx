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
  metricByMonth,
} from "../utils/dataHelpers";
import type { NewsEvent, EventMetric } from "../types";

// Count incidents that have at least one occurrence of a metric name
function countWithMetric(
  events: NewsEvent[],
  metrics: EventMetric[],
  metricName: string
): number {
  const ids = new Set(events.map((e) => e.incident_id));
  const matched = new Set(
    metrics
      .filter((m) => ids.has(m.incident_id) && m.metric_name === metricName && m.value)
      .map((m) => m.incident_id)
  );
  return matched.size;
}

// Count unique values for a field across events
function countUnique(events: NewsEvent[], field: keyof NewsEvent): number {
  return new Set(events.map((e) => e[field]).filter(Boolean)).size;
}

const CROP_COLORS = [
  "#10B981", // emerald  — Aman paddy
  "#34D399", // light green — Boro paddy
  "#F59E0B", // amber — potato
  "#FBBF24", // yellow — maize
  "#6EE7B7", // teal — others
  "#A7F3D0",
  "#D1FAE5",
];

export default function CropDashboard() {
  const { events, metrics, loading, error } = useData();

  if (loading) return <Spinner color="#10B981" />;
  if (error) return <ErrorBox message={error.message} />;

  const crops = filterByType(events, "crop_report");

  // ── Stat card values ──────────────────────────────────────────────────
  const totalAreaHa = sumMetric(crops, metrics, "area_hectares");
  const reportsWithYield = countWithMetric(crops, metrics, "yield_value");
  const uniqueCrops = countUnique(crops, "subtype");

  // ── Chart data ────────────────────────────────────────────────────────
  const monthlyCount = groupByMonth(crops).map((d) => ({
    month: d.month,
    value: d.count,
  }));

  const monthlyArea = metricByMonth(crops, metrics, "area_hectares");

  const cropTypeData = groupBySubtype(crops);

  const byDistrict = groupByDistrict(crops, 10).map((d) => ({
    label: d.district,
    value: d.count,
  }));

  return (
    <div className="space-y-6">
      <DashboardHeader
        icon="🌾"
        title="Crop Production"
        subtitle="Agricultural reports, harvest data, and crop damage incidents"
        count={crops.length}
        color="#10B981"
      />

      {/* Stat cards */}
      <div className="mb-6 grid grid-cols-2 gap-4 sm:grid-cols-4">
        <StatCard
          title="Total Reports"
          value={crops.length}
          color="#10B981"
          icon="🌾"
        />
        <StatCard
          title="Area Affected (ha)"
          value={Math.round(totalAreaHa)}
          color="#F59E0B"
          icon="🗺️"
        />
        <StatCard
          title="Reports with Yield"
          value={reportsWithYield}
          color="#3B82F6"
          icon="📊"
        />
        <StatCard
          title="Crop Types"
          value={uniqueCrops}
          color="#8B5CF6"
          icon="🌱"
        />
      </div>

      {/* Monthly trend + crop type donut */}
      <div className="mb-6 grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <MonthlyBarChart
            data={monthlyCount}
            color="#10B981"
            title="Reports by Month"
            label="Reports"
          />
        </div>
        <DonutChart
          data={cropTypeData}
          title="Crop Types"
          colors={CROP_COLORS}
        />
      </div>

      {/* Area affected trend + top districts */}
      <div className="mb-6 grid grid-cols-1 gap-4 lg:grid-cols-2">
        <LineAreaChart
          data={monthlyArea}
          color="#F59E0B"
          title="Area Affected by Month (hectares)"
          label="Hectares"
        />
        <HorizontalBarChart
          data={byDistrict}
          color="#10B981"
          title="Top 10 Districts by Reports"
        />
      </div>

      {/* Incidents table */}
      <IncidentTable events={crops} />
    </div>
  );
}
