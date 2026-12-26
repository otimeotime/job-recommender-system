<script setup lang="ts">
// Minimal ECharts wrapper: renders `option` (a function of the theme's colors), resizes with
// its container, and redraws when the theme changes so the chart follows the light/dark tokens.
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import * as echarts from 'echarts/core'
import type { EChartsOption } from 'echarts'
import { BarChart, HeatmapChart, LineChart, ScatterChart } from 'echarts/charts'
import { GridComponent, LegendComponent, TooltipComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import { themeColors, type ChartColors } from '../charts'
import { store } from '../store'

// Only the pieces used, so the page loads less JavaScript. Add a chart type here before using it.
echarts.use([BarChart, LineChart, ScatterChart, HeatmapChart, GridComponent, LegendComponent, TooltipComponent, CanvasRenderer])

const props = defineProps<{ option: (c: ChartColors) => EChartsOption; height?: number }>()
const el = ref<HTMLDivElement>()
let chart: echarts.ECharts | null = null
let observer: ResizeObserver | null = null

function colors(): ChartColors {
  const css = getComputedStyle(document.documentElement)
  const v = (name: string) => css.getPropertyValue(name).trim()
  return {
    series: v('--app-primary'),
    text: v('--app-text'),
    muted: v('--app-text-muted'),
    grid: v('--app-surface-2'),
    surface: v('--app-surface'),
    font: v('--font-sans'),
    dark: store.theme === 'dark',
    ...themeColors(store.theme === 'dark'),
  }
}

function render() {
  const c = colors()
  chart?.setOption({ textStyle: { fontFamily: c.font }, ...props.option(c) }, true)
}

onMounted(() => {
  chart = echarts.init(el.value!)
  render()
  observer = new ResizeObserver(() => chart?.resize())
  observer.observe(el.value!)
})
watch(() => [props.option, store.theme], () => requestAnimationFrame(render))
onBeforeUnmount(() => {
  observer?.disconnect()
  chart?.dispose()
})
</script>

<template>
  <div ref="el" :style="{ height: `${height ?? 300}px`, width: '100%' }" />
</template>
