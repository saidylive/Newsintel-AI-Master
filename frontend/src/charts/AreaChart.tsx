'use client'
import { useEffect, useState } from 'react'
import dynamic from 'next/dynamic'
import type { ApexOptions } from 'apexcharts'
import Card from '../components/ui/Card'
import { CHART_FONT, CHART_GRID_COLOR, CHART_LABEL_COLOR } from '../constants/theme'

const ReactApexChart = dynamic(() => import('react-apexcharts'), { ssr: false })

export interface AreaChartProps {
  data: Array<{ month: string; value: number }>
  color: string
  title: string
  label: string
}

export default function AreaChart({ data, color, title, label }: AreaChartProps) {
  const [mounted, setMounted] = useState(false)
  useEffect(() => setMounted(true), [])

  const options: ApexOptions = {
    colors: [color],
    chart: {
      fontFamily: CHART_FONT,
      type: 'area',
      height: 220,
      toolbar: { show: false },
      background: 'transparent',
      animations: { enabled: false },
    },
    stroke: { curve: 'smooth', width: 2 },
    fill: {
      type: 'gradient',
      gradient: { opacityFrom: 0.3, opacityTo: 0.02 },
    },
    markers: { size: 0, hover: { size: 5 } },
    dataLabels: { enabled: false },
    xaxis: {
      categories: data.map((d) => d.month),
      axisBorder: { show: false },
      axisTicks: { show: false },
      labels: { style: { fontSize: '11px', colors: CHART_LABEL_COLOR, fontFamily: CHART_FONT } },
      tooltip: { enabled: false },
    },
    yaxis: {
      labels: { style: { fontSize: '11px', colors: CHART_LABEL_COLOR, fontFamily: CHART_FONT } },
    },
    grid: {
      xaxis: { lines: { show: false } },
      yaxis: { lines: { show: true } },
      borderColor: CHART_GRID_COLOR,
      strokeDashArray: 4,
    },
    tooltip: { x: { format: 'MMM yyyy' }, theme: 'light' },
  }

  if (!mounted) return <Card title={title}><div style={{ height: 220 }} /></Card>

  return (
    <Card title={title}>
      <ReactApexChart
        options={options}
        series={[{ name: label, data: data.map((d) => d.value) }]}
        type="area"
        height={220}
      />
    </Card>
  )
}
