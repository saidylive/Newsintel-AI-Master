'use client'
import { useEffect, useState } from 'react'
import dynamic from 'next/dynamic'
import type { ApexOptions } from 'apexcharts'
import Card from '../components/ui/Card'
import { CHART_FONT, CHART_GRID_COLOR, CHART_LABEL_COLOR } from '../constants/theme'

const ReactApexChart = dynamic(() => import('react-apexcharts'), { ssr: false })

export interface HorizontalBarChartProps {
  data: Array<{ label: string; value: number }>
  color: string
  title: string
}

export default function HorizontalBarChart({ data, color, title }: HorizontalBarChartProps) {
  const [mounted, setMounted] = useState(false)
  useEffect(() => setMounted(true), [])

  const options: ApexOptions = {
    colors: [color],
    chart: {
      fontFamily: CHART_FONT,
      type: 'bar',
      toolbar: { show: false },
      background: 'transparent',
      animations: { enabled: false },
    },
    plotOptions: {
      bar: {
        horizontal: true,
        barHeight: '55%',
        borderRadius: 4,
        borderRadiusApplication: 'end',
      },
    },
    dataLabels: { enabled: false },
    xaxis: {
      categories: data.map((d) => d.label),
      axisBorder: { show: false },
      axisTicks: { show: false },
      labels: { style: { fontSize: '11px', colors: CHART_LABEL_COLOR, fontFamily: CHART_FONT } },
    },
    yaxis: {
      labels: { style: { fontSize: '11px', colors: '#374151', fontFamily: CHART_FONT } },
    },
    grid: {
      xaxis: { lines: { show: true } },
      borderColor: CHART_GRID_COLOR,
      strokeDashArray: 4,
    },
    tooltip: { y: { formatter: (val: number) => `${val}` }, theme: 'light' },
  }

  if (!mounted) return <Card title={title}><div style={{ height: Math.max(200, data.length * 32) }} /></Card>

  return (
    <Card title={title}>
      <ReactApexChart
        options={options}
        series={[{ name: title, data: data.map((d) => d.value) }]}
        type="bar"
        height={Math.max(200, data.length * 32)}
      />
    </Card>
  )
}
