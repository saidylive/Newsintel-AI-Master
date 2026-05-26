'use client'
import { useEffect, useState } from "react";
import dynamic from "next/dynamic";
import type { ApexOptions } from "apexcharts";

const Chart = dynamic(() => import("react-apexcharts"), { ssr: false });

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
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);

  const options: ApexOptions = {
    colors: colors.slice(0, data.length),
    chart: {
      fontFamily: "Outfit, sans-serif",
      type: "donut",
      background: "transparent",
    },
    labels: data.map((d) => d.name),
    legend: {
      show: true,
      position: "bottom",
      fontFamily: "Outfit, sans-serif",
      fontSize: "12px",
      labels: { colors: "#6B7280" },
    },
    dataLabels: {
      enabled: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      formatter: (_val: number, opts: any) =>
        opts.w.globals.series[opts.seriesIndex].toString(),
      style: { fontFamily: "Outfit, sans-serif", fontSize: "11px" },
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
                w.globals.seriesTotals.reduce((a: number, b: number) => a + b, 0).toString(),
            },
          },
        },
      },
    },
    stroke: { width: 2 },
    tooltip: { y: { formatter: (val: number) => `${val}` }, theme: "light" },
  };

  return (
    <div className="rounded-xl bg-white p-5 shadow-sm">
      <h3 className="mb-1 text-sm font-semibold text-gray-700">{title}</h3>
      {mounted && (
        <Chart
          options={options}
          series={data.map((d) => d.value)}
          type="donut"
          height={260}
        />
      )}
      {!mounted && <div style={{ height: 260 }} />}
    </div>
  );
}
