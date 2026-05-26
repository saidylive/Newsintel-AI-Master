import Chart from "react-apexcharts";
import type { ApexOptions } from "apexcharts";

interface Props {
  data: { month: string; value: number }[];
  color: string;
  title: string;
  label?: string;
}

export default function MonthlyBarChart({ data, color, title, label }: Props) {
  const options: ApexOptions = {
    colors: [color],
    chart: {
      fontFamily: "Outfit, sans-serif",
      type: "bar",
      height: 220,
      toolbar: { show: false },
    },
    plotOptions: {
      bar: {
        horizontal: false,
        columnWidth: "45%",
        borderRadius: 4,
        borderRadiusApplication: "end",
      },
    },
    dataLabels: { enabled: false },
    stroke: { show: true, width: 3, colors: ["transparent"] },
    xaxis: {
      categories: data.map((d) => d.month.slice(0, 7)),
      axisBorder: { show: false },
      axisTicks: { show: false },
      labels: { style: { fontSize: "11px", colors: "#6B7280" } },
    },
    yaxis: { labels: { style: { fontSize: "11px", colors: "#6B7280" } } },
    grid: { yaxis: { lines: { show: true } }, borderColor: "#F3F4F6" },
    fill: { opacity: 1 },
    tooltip: { y: { formatter: (val: number) => `${val}` } },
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
          series={[{ name: label ?? title, data: data.map((d) => d.value) }]}
          type="bar"
          height={220}
        />
      </div>
    </div>
  );
}
