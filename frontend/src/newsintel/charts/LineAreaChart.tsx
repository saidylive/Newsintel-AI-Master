import Chart from "react-apexcharts";
import type { ApexOptions } from "apexcharts";

interface Props {
  data: { month: string; value: number }[];
  color: string;
  title: string;
  label: string;
}

export default function LineAreaChart({ data, color, title, label }: Props) {
  const options: ApexOptions = {
    colors: [color],
    chart: {
      fontFamily: "Outfit, sans-serif",
      type: "area",
      height: 220,
      toolbar: { show: false },
    },
    stroke: { curve: "smooth", width: 2 },
    fill: {
      type: "gradient",
      gradient: { opacityFrom: 0.4, opacityTo: 0 },
    },
    markers: { size: 0, hover: { size: 5 } },
    dataLabels: { enabled: false },
    xaxis: {
      categories: data.map((d) => d.month),
      axisBorder: { show: false },
      axisTicks: { show: false },
      labels: { style: { fontSize: "11px", colors: "#6B7280" } },
      tooltip: { enabled: false },
    },
    yaxis: { labels: { style: { fontSize: "11px", colors: "#6B7280" } } },
    grid: {
      xaxis: { lines: { show: false } },
      yaxis: { lines: { show: true } },
      borderColor: "#F3F4F6",
    },
    tooltip: { x: { format: "MMM yyyy" } },
  };

  return (
    <div className="rounded-2xl border border-gray-200 bg-white dark:border-gray-700 dark:bg-gray-800">
      <div className="px-6 py-4">
        <h3 className="text-sm font-medium text-gray-700 dark:text-gray-300">
          {title}
        </h3>
      </div>
      <div className="border-t border-gray-100 px-4 pb-4 dark:border-gray-700">
        <Chart
          options={options}
          series={[{ name: label, data: data.map((d) => d.value) }]}
          type="area"
          height={220}
        />
      </div>
    </div>
  );
}
