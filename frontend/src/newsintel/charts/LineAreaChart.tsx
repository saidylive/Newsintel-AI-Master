'use client'
import { useEffect, useState } from "react";
import dynamic from "next/dynamic";
import type { ApexOptions } from "apexcharts";

const Chart = dynamic(() => import("react-apexcharts"), { ssr: false });

interface Props {
  data: { month: string; value: number }[];
  color: string;
  title: string;
  label: string;
}

export default function LineAreaChart({ data, color, title, label }: Props) {
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);

  const options: ApexOptions = {
    colors: [color],
    chart: {
      fontFamily: "Outfit, sans-serif",
      type: "area",
      height: 220,
      toolbar: { show: false },
      background: "transparent",
    },
    stroke: { curve: "smooth", width: 2 },
    fill: {
      type: "gradient",
      gradient: { opacityFrom: 0.3, opacityTo: 0.02 },
    },
    markers: { size: 0, hover: { size: 5 } },
    dataLabels: { enabled: false },
    xaxis: {
      categories: data.map((d) => d.month),
      axisBorder: { show: false },
      axisTicks: { show: false },
      labels: { style: { fontSize: "11px", colors: "#9CA3AF", fontFamily: "Outfit, sans-serif" } },
      tooltip: { enabled: false },
    },
    yaxis: { labels: { style: { fontSize: "11px", colors: "#9CA3AF", fontFamily: "Outfit, sans-serif" } } },
    grid: {
      xaxis: { lines: { show: false } },
      yaxis: { lines: { show: true } },
      borderColor: "#F1F5F9",
      strokeDashArray: 4,
    },
    tooltip: { x: { format: "MMM yyyy" }, theme: "light" },
  };

  return (
    <div className="rounded-xl bg-white p-5 shadow-sm">
      <h3 className="mb-1 text-sm font-semibold text-gray-700">{title}</h3>
      {mounted && (
        <Chart
          options={options}
          series={[{ name: label, data: data.map((d) => d.value) }]}
          type="area"
          height={220}
        />
      )}
      {!mounted && <div style={{ height: 220 }} />}
    </div>
  );
}
