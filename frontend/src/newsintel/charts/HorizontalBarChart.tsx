import Chart from "react-apexcharts";
import type { ApexOptions } from "apexcharts";

interface Props {
  data: { label: string; value: number }[];
  color: string;
  title: string;
}

export default function HorizontalBarChart({ data, color, title }: Props) {
  const options: ApexOptions = {
    colors: [color],
    chart: {
      fontFamily: "Outfit, sans-serif",
      type: "bar",
      height: 260,
      toolbar: { show: false },
    },
    plotOptions: {
      bar: {
        horizontal: true,
        barHeight: "55%",
        borderRadius: 4,
        borderRadiusApplication: "end",
      },
    },
    dataLabels: { enabled: false },
    xaxis: {
      axisBorder: { show: false },
      axisTicks: { show: false },
      labels: { style: { fontSize: "11px", colors: "#6B7280" } },
    },
    yaxis: {
      categories: data.map((d) => d.label),
      labels: { style: { fontSize: "11px", colors: "#374151" } },
    },
    grid: { xaxis: { lines: { show: true } }, borderColor: "#F3F4F6" },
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
          options={{
            ...options,
            xaxis: {
              ...options.xaxis,
              categories: data.map((d) => d.label),
            },
          }}
          series={[{ name: title, data: data.map((d) => d.value) }]}
          type="bar"
          height={Math.max(200, data.length * 32)}
        />
      </div>
    </div>
  );
}
