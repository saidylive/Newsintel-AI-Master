import Chart from "react-apexcharts";
import type { ApexOptions } from "apexcharts";

interface Props {
  data: { name: string; value: number }[];
  title: string;
  colors?: string[];
}

const DEFAULT_COLORS = [
  "#465FFF", "#F59E0B", "#EF4444", "#10B981",
  "#8B5CF6", "#F97316", "#06B6D4", "#84CC16",
];

export default function DonutChart({ data, title, colors = DEFAULT_COLORS }: Props) {
  const options: ApexOptions = {
    colors: colors.slice(0, data.length),
    chart: { fontFamily: "Outfit, sans-serif", type: "donut" },
    labels: data.map((d) => d.name),
    legend: {
      show: true,
      position: "bottom",
      fontFamily: "Outfit, sans-serif",
      fontSize: "12px",
    },
    dataLabels: {
      enabled: true,
      formatter: (_val: number, opts: { seriesIndex: number; w: { globals: { series: number[] } } }) =>
        opts.w.globals.series[opts.seriesIndex].toString(),
    },
    plotOptions: {
      pie: {
        donut: {
          size: "65%",
          labels: {
            show: true,
            total: {
              show: true,
              label: "Total",
              fontSize: "13px",
              fontFamily: "Outfit, sans-serif",
              color: "#6B7280",
              formatter: (w) =>
                w.globals.seriesTotals
                  .reduce((a: number, b: number) => a + b, 0)
                  .toString(),
            },
          },
        },
      },
    },
    stroke: { width: 2 },
    tooltip: { y: { formatter: (val: number) => `${val} incidents` } },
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
          series={data.map((d) => d.value)}
          type="donut"
          height={260}
        />
      </div>
    </div>
  );
}
