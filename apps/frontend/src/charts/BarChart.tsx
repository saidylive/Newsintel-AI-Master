'use client'
import { useEffect, useState } from 'react'
import dynamic from 'next/dynamic'
import type { ApexOptions } from 'apexcharts'
import Card from '../components/ui/Card'
import { CHART_FONT, CHART_GRID_COLOR, CHART_LABEL_COLOR } from '../constants/theme'

const ReactApexChart = dynamic(() => import('react-apexcharts'), { ssr: false })

export interface BarChartProps {
  data: Array<{ month: string; value: number }>
  color: string
  title: string
  label?: string
}

export default function BarChart({ data, color, title, label }: BarChartProps) {
  const [mounted, setMounted] = useState(false)
  useEffect(() => setMounted(true), [])

  const options: ApexOptions = {
    colors: [color],
    chart: {
      fontFamily: CHART_FONT,
      type: 'bar',
      height: 220,
      toolbar: { show: false },
      background: 'transparent',
      animations: { enabled: false },
    },
    plotOptions: {
      bar: {
        horizontal: false,
        columnWidth: '45%',
        borderRadius: 4,
        borderRadiusApplication: 'end',
      },
    },
    dataLabels: { enabled: false },
    stroke: { show: true, width: 3, colors: ['transparent'] },
    xaxis: {
      categories: data.map((d) => d.month.slice(0, 7)),
      axisBorder: { show: false },
      axisTicks: { show: false },
      labels: { style: { fontSize: '11px', colors: CHART_LABEL_COLOR, fontFamily: CHART_FONT } },
    },
    yaxis: {
      labels: { style: { fontSize: '11px', colors: CHART_LABEL_COLOR, fontFamily: CHART_FONT } },
    },
    grid: {
      yaxis: { lines: { show: true } },
      borderColor: CHART_GRID_COLOR,
      strokeDashArray: 4,
    },
    fill: { opacity: 1 },
    tooltip: { y: { formatter: (val: number) => `${val}` }, theme: 'light' },
  }

  if (!mounted) return <Card title={title}><div style={{ height: 220 }} /></Card>

  return (
    <Card title={title}>
      <ReactApexChart
        options={options}
        series={[{ name: label ?? title, data: data.map((d) => d.value) }]}
        type="bar"
        height={220}
      />
    </Card>
  )
}
