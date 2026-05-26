'use client'
import { useEffect, useState } from "react";
import dynamic from "next/dynamic";
import type { ApexOptions } from "apexcharts";

const Chart = dynamic(() => import("react-apexcharts"), { ssr: false });

interface Props {
  data: { month: string; value: number }[];
  color: string;
  title: string;
  label?: string;
}

export default function MonthlyBarChart({ data, color, title, label }: Props) {
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);

  const options: ApexOptions = {
    colors: [color],
    chart: {
      fontFamily: "Outfit, sans-serif",
      type: "bar",
      height: 220,
      toolbar: { show: false },
      background: "transparent",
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
      labels: { style: { fontSize: "11px", colors: "#9CA3AF", fontFamily: "Outfit, sans-serif" } },
    },
    yaxis: { labels: { style: { fontSize: "11px", colors: "#9CA3AF", fontFamily: "Outfit, sans-serif" } } },
    grid: { yaxis: { lines: { show: true } }, borderColor: "#F1F5F9", strokeDashArray: 4 },
    fill: { opacity: 1 },
    tooltip: { y: { formatter: (val: number) => `${val}` }, theme: "light" },
  };

  return (
    <div className="rounded-xl bg-white p-5 shadow-sm">
      <h3 className="mb-1 text-sm font-semibold text-gray-700">{title}</h3>
      {mounted && (
        <Chart
          options={options}
          series={[{ name: label ?? title, data: data.map((d) => d.value) }]}
          type="bar"
          height={220}
        />
      )}
      {!mounted && <div style={{ height: 220 }} />}
    </div>
  );
}
