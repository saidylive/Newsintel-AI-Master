'use client'
import { useEffect, useState } from "react";
import dynamic from "next/dynamic";
import type { ApexOptions } from "apexcharts";

const Chart = dynamic(() => import("react-apexcharts"), { ssr: false });

interface Props {
  data: { label: string; value: number }[];
  color: string;
  title: string;
}

export default function HorizontalBarChart({ data, color, title }: Props) {
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);

  const options: ApexOptions = {
    colors: [color],
    chart: {
      fontFamily: "Outfit, sans-serif",
      type: "bar",
      toolbar: { show: false },
      background: "transparent",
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
      categories: data.map((d) => d.label),
      axisBorder: { show: false },
      axisTicks: { show: false },
      labels: { style: { fontSize: "11px", colors: "#9CA3AF", fontFamily: "Outfit, sans-serif" } },
    },
    yaxis: {
      labels: { style: { fontSize: "11px", colors: "#374151", fontFamily: "Outfit, sans-serif" } },
    },
    grid: { xaxis: { lines: { show: true } }, borderColor: "#F1F5F9", strokeDashArray: 4 },
    tooltip: { y: { formatter: (val: number) => `${val}` }, theme: "light" },
  };

  const height = Math.max(200, data.length * 32);

  return (
    <div className="rounded-xl bg-white p-5 shadow-sm">
      <h3 className="mb-1 text-sm font-semibold text-gray-700">{title}</h3>
      {mounted && (
        <Chart
          options={options}
          series={[{ name: title, data: data.map((d) => d.value) }]}
          type="bar"
          height={height}
        />
      )}
      {!mounted && <div style={{ height }} />}
    </div>
  );
}
