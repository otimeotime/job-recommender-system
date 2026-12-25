<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import type { EChartsOption } from 'echarts'
import { IconAlertTriangle, IconChartBar, IconTable } from '@tabler/icons-vue'
import { api, type Count, type Stats } from '../api'
import { alpha, inkOn, rampColor, themeColors, type ChartColors } from '../charts'
import EChart from '../components/EChart.vue'
import { EMPLOYMENT, WORKPLACE, countryName } from '../format'
import { store } from '../store'

// Each chart's form follows the data's job:
//   trend over time → area line · one whole split → segmented bar · parts compared → ranked bars
//   several wholes split the same way → 100% stacked bars · two-way magnitude → heatmap
//   spread per group → range (quartile) plot · distribution → histogram.
// Single series use the theme ink; categories use the validated palette in fixed order
// (remote, hybrid, onsite; "unknown" is grey). Every chart has a table view.
const stats = ref<Stats | null>(null)
const error = ref('')
const asTable = ref<Record<string, boolean>>({})

onMounted(async () => {
  try {
    stats.value = await api.stats()
  } catch (e) {
    error.value = (e as Error).message
  }
})

const fmt = (n: number) => n.toLocaleString('vi-VN')
const pct = (x: number) => `${(x * 100).toLocaleString('vi-VN', { maximumFractionDigits: 1 })}%`
const usdK = (n: number) => `${Math.round(n / 1000).toLocaleString('vi-VN')}k`
const unlabelled = (k: string) => k || '(chưa gán)'
const workplace = (k: string) => WORKPLACE[k] ?? k
const employment = (k: string) => EMPLOYMENT[k] ?? k
const rowsHeight = (n: number) => Math.max(120, n * 26 + 40)
const MONO = 'JetBrains Mono, monospace'

// Workplace types keep one colour each everywhere on the page (colour follows the entity)
const WP_ORDER = ['remote', 'hybrid', 'onsite', 'unknown']
const palette = computed(() => themeColors(store.theme === 'dark'))
const wpColor = (k: string, p = palette.value) => (k === 'unknown' ? p.other : p.cat[WP_ORDER.indexOf(k)] ?? p.other)

// ── Shared pieces ──
function axisTooltip(c: ChartColors, formatter?: (params: unknown) => string) {
  return {
    trigger: 'axis' as const,
    axisPointer: { type: 'shadow' as const, shadowStyle: { color: c.grid } },
    backgroundColor: c.surface,
    borderWidth: 0,
    textStyle: { color: c.text, fontFamily: c.font },
    valueFormatter: (v: unknown) => fmt(Number(v)),
    ...(formatter ? { formatter } : {}),
  }
}

function hbar(rows: Count[], label: (k: string) => string) {
  return (c: ChartColors): EChartsOption => {
    const data = [...rows].reverse()
    return {
      grid: { left: 8, right: 56, top: 4, bottom: 4, containLabel: true },
      tooltip: axisTooltip(c),
      xAxis: { type: 'value', splitLine: { lineStyle: { color: c.grid } }, axisLabel: { color: c.muted } },
      yAxis: {
        type: 'category', data: data.map((r) => label(r.key)), axisTick: { show: false }, axisLine: { show: false },
        axisLabel: { color: c.text, width: 190, overflow: 'truncate' },
      },
      series: [{
        type: 'bar', data: data.map((r) => r.count), barMaxWidth: 14, barCategoryGap: '30%',
        itemStyle: { color: c.series, borderRadius: [0, 4, 4, 0] },
        label: { show: true, position: 'right', color: c.muted, fontFamily: MONO, fontSize: 11, formatter: (p) => fmt(Number(p.value)) },
      }],
    }
  }
}

// Trend: one area line
function area(rows: Count[]) {
  return (c: ChartColors): EChartsOption => ({
    grid: { left: 8, right: 16, top: 16, bottom: 4, containLabel: true },
    tooltip: { ...axisTooltip(c), axisPointer: { type: 'line', lineStyle: { color: c.muted, type: 'dashed' } } },
    xAxis: { type: 'category', boundaryGap: false, data: rows.map((r) => r.key), axisTick: { show: false },
             axisLine: { lineStyle: { color: c.grid } }, axisLabel: { color: c.muted } },
    yAxis: { type: 'value', splitLine: { lineStyle: { color: c.grid } }, axisLabel: { color: c.muted } },
    series: [{
      type: 'line', data: rows.map((r) => r.count), symbol: 'circle', symbolSize: 8, showSymbol: false,
      lineStyle: { width: 2, color: c.series }, itemStyle: { color: c.series, borderColor: c.surface, borderWidth: 2 },
      areaStyle: { color: { type: 'linear', x: 0, y: 0, x2: 0, y2: 1,
        colorStops: [{ offset: 0, color: alpha(c.series, 0.22) }, { offset: 1, color: alpha(c.series, 0) }] } },
    }],
  })
}

// Distribution: histogram columns
function columns(rows: Count[]) {
  return (c: ChartColors): EChartsOption => ({
    grid: { left: 8, right: 8, top: 20, bottom: 4, containLabel: true },
    tooltip: axisTooltip(c),
    xAxis: { type: 'category', data: rows.map((r) => r.key), axisTick: { show: false },
             axisLine: { lineStyle: { color: c.grid } }, axisLabel: { color: c.muted } },
    yAxis: { type: 'value', splitLine: { lineStyle: { color: c.grid } }, axisLabel: { color: c.muted } },
    series: [{ type: 'bar', data: rows.map((r) => r.count), barCategoryGap: '12%', itemStyle: { color: c.series, borderRadius: [4, 4, 0, 0] },
               label: { show: true, position: 'top', color: c.muted, fontFamily: MONO, fontSize: 11, formatter: (p) => fmt(Number(p.value)) } }],
  })
}

// Several wholes split the same way: 100% stacked bars, one per family
function stacked100(s: Stats) {
  const families = [...new Set(s.family_workplace.map((x) => x.row))]
  const total = (f: string) => s.family_workplace.filter((x) => x.row === f).reduce((a, x) => a + x.count, 0)
  const share = (f: string, w: string) => (s.family_workplace.find((x) => x.row === f && x.col === w)?.count ?? 0) / (total(f) || 1)
  const rows = [...families].reverse()
  return (c: ChartColors): EChartsOption => ({
    grid: { left: 8, right: 16, top: 36, bottom: 4, containLabel: true },
    legend: { top: 0, left: 0, icon: 'roundRect', itemWidth: 10, itemHeight: 10, textStyle: { color: c.text } },
    tooltip: axisTooltip(c, (params) => {
      const list = params as { axisValue: string; seriesName: string; value: number; color: string }[]
      const f = list[0].axisValue
      return `<b>${f}</b> · ${fmt(total(f))} tin<br>` +
        list.map((p) => `<span style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${p.color};margin-right:6px"></span>${p.seriesName}: ${pct(p.value)}`).join('<br>')
    }),
    xAxis: { type: 'value', max: 1, splitLine: { show: false }, axisLabel: { color: c.muted, formatter: (v: number) => `${v * 100}%` } },
    yAxis: { type: 'category', data: rows, axisTick: { show: false }, axisLine: { show: false }, axisLabel: { color: c.text, width: 190, overflow: 'truncate' } },
    series: WP_ORDER.map((w) => {
      const color = wpColor(w, c)
      return {
        name: workplace(w), type: 'bar' as const, stack: 'all', barWidth: 16, data: rows.map((f) => share(f, w)),
        itemStyle: { color, borderColor: c.surface, borderWidth: 1 },
        label: { show: true, color: inkOn(color), fontSize: 11, fontFamily: MONO,
                 formatter: (p: { value: unknown }) => (Number(p.value) >= 0.09 ? `${Math.round(Number(p.value) * 100)}%` : '') },
      }
    }),
  })
}

// Two-way magnitude: country × family heatmap, sequential blue, count printed in each cell
function heatmap(s: Stats) {
  const countries = [...new Set(s.country_family.map((x) => x.row))]
  const families = [...new Set(s.country_family.map((x) => x.col))]
  const max = Math.max(1, ...s.country_family.map((x) => x.count))
  return (c: ChartColors): EChartsOption => ({
    grid: { left: 8, right: 8, top: 8, bottom: 4, containLabel: true },
    tooltip: {
      backgroundColor: c.surface, borderWidth: 0, textStyle: { color: c.text, fontFamily: c.font },
      formatter: (p: unknown) => {
        const [x, y, v] = (p as { value: [number, number, number] }).value
        return `${countryName(countries[y])} · ${families[x]}<br><b>${fmt(v)}</b> tin`
      },
    },
    xAxis: { type: 'category', data: families, position: 'top', axisTick: { show: false }, axisLine: { show: false },
             axisLabel: { color: c.muted, interval: 0, width: 92, overflow: 'break', fontSize: 11 } },
    yAxis: { type: 'category', data: countries.map(countryName), inverse: true, axisTick: { show: false }, axisLine: { show: false },
             axisLabel: { color: c.text } },
    series: [{
      type: 'heatmap',
      data: s.country_family.map((x) => {
        const fill = x.count ? rampColor(c.seq, Math.sqrt(x.count / max)) : c.grid
        return { value: [families.indexOf(x.col), countries.indexOf(x.row), x.count],
                 itemStyle: { color: fill, borderColor: c.surface, borderWidth: 2, borderRadius: 3 },
                 label: { show: true, color: x.count ? inkOn(fill) : c.muted, fontFamily: MONO, fontSize: 11, formatter: () => (x.count ? fmt(x.count) : '·') } }
      }),
    }],
  })
}

// Spread per group: quartile range bar with the median as a dot
function salaryRanges(s: Stats) {
  const rows = [...s.salary_by_family].reverse()
  return (c: ChartColors): EChartsOption => ({
    grid: { left: 8, right: 24, top: 8, bottom: 4, containLabel: true },
    tooltip: axisTooltip(c, (params) => {
      const r = rows[(params as { dataIndex: number }[])[0].dataIndex]
      return `<b>${r.key}</b> · ${fmt(r.n)} tin có lương<br>Trung vị <b>$${usdK(r.median)}</b><br>Khoảng giữa (25–75%): $${usdK(r.p25)} – $${usdK(r.p75)}`
    }),
    xAxis: { type: 'value', splitLine: { lineStyle: { color: c.grid } }, axisLabel: { color: c.muted, formatter: (v: number) => `$${usdK(v)}` } },
    yAxis: { type: 'category', data: rows.map((r) => r.key), axisTick: { show: false }, axisLine: { show: false },
             axisLabel: { color: c.text, width: 190, overflow: 'truncate' } },
    series: [
      { type: 'bar', stack: 'r', data: rows.map((r) => r.p25), itemStyle: { color: 'transparent' }, barWidth: 10, silent: true },
      { type: 'bar', stack: 'r', data: rows.map((r) => r.p75 - r.p25), barWidth: 10,
        itemStyle: { color: alpha(c.series, 0.3), borderRadius: 4 } },
      // median values are in the tooltip and the table; printed beside the dot they collide with the bar
      { type: 'scatter', data: rows.map((r) => r.median), symbolSize: 10, itemStyle: { color: c.series, borderColor: c.surface, borderWidth: 2 } },
    ],
  })
}

// ── Page content ──
type Table = { head: string[]; rows: (string | number)[][] }
interface ChartDef { id: string; title: string; sub?: string; wide?: boolean; height: number; option?: (c: ChartColors) => EChartsOption; table: Table; html?: 'segments' }

const countTable = (rows: Count[], label: (k: string) => string, head = 'Nhóm'): Table =>
  ({ head: [head, 'Số tin'], rows: rows.map((r) => [label(r.key), fmt(r.count)]) })

const segments = computed(() => {
  const s = stats.value
  if (!s) return []
  const total = s.by_workplace.reduce((a, r) => a + r.count, 0) || 1
  return WP_ORDER.map((k) => ({ key: k, label: workplace(k), count: s.by_workplace.find((r) => r.key === k)?.count ?? 0 }))
    .filter((x) => x.count)
    .map((x) => ({ ...x, share: x.count / total, color: wpColor(x.key) }))
})

const kpis = computed(() => {
  const s = stats.value
  if (!s) return []
  return [
    { label: 'Công việc', value: fmt(s.total_jobs), spark: s.by_month.map((m) => m.count), note: 'theo tháng' },
    { label: 'Công ty', value: fmt(s.total_companies), note: `trung bình ${fmt(Math.round(s.total_jobs / (s.total_companies || 1)))} tin mỗi công ty` },
    { label: 'Tin mới 30 ngày', value: fmt(s.new_last_30d), note: `${pct(s.new_last_30d / (s.total_jobs || 1))} tổng số tin` },
    { label: 'Remote', value: pct(s.remote_share), meter: s.remote_share, note: 'làm từ xa hoàn toàn' },
    { label: 'Có thông tin lương', value: fmt(s.with_salary), meter: s.with_salary / (s.total_jobs || 1), note: pct(s.with_salary / (s.total_jobs || 1)) },
    { label: 'Lương trung vị', value: s.median_salary_usd ? `$${usdK(s.median_salary_usd)}` : '—', note: 'USD / năm, điểm giữa khoảng lương' },
  ]
})

function sparkPath(values: number[], w = 120, h = 30) {
  if (values.length < 2) return ''
  const max = Math.max(...values), min = Math.min(...values)
  const y = (v: number) => h - 2 - ((v - min) / (max - min || 1)) * (h - 4)
  return values.map((v, i) => `${i ? 'L' : 'M'} ${((i / (values.length - 1)) * w).toFixed(1)} ${y(v).toFixed(1)}`).join(' ')
}

const charts = computed<ChartDef[]>(() => {
  const s = stats.value
  if (!s) return []
  const salaryCount = s.salary_usd.reduce((a, c) => a + c.count, 0)
  const countries = [...new Set(s.country_family.map((x) => x.row))]
  const cfFamilies = [...new Set(s.country_family.map((x) => x.col))]
  const fwFamilies = [...new Set(s.family_workplace.map((x) => x.row))]
  return [
    { id: 'month', title: 'Số tin theo tháng đăng', sub: '18 tháng gần nhất', wide: true, height: 260,
      option: area(s.by_month), table: countTable(s.by_month, unlabelled, 'Tháng') },
    { id: 'workplace', title: 'Hình thức làm việc', sub: 'toàn bộ tin', height: 150, html: 'segments',
      table: countTable(s.by_workplace, workplace, 'Hình thức') },
    { id: 'employment', title: 'Loại hợp đồng', height: rowsHeight(s.by_employment.length),
      option: hbar(s.by_employment, employment), table: countTable(s.by_employment, employment, 'Loại') },
    { id: 'family-workplace', title: 'Hình thức làm việc theo ngành', sub: `${fwFamilies.length} ngành nhiều tin nhất, tỉ lệ trong ngành`, wide: true,
      height: rowsHeight(fwFamilies.length) + 30, option: stacked100(s),
      table: { head: ['Ngành', ...WP_ORDER.map(workplace)], rows: fwFamilies.map((f) => {
        const cells = WP_ORDER.map((w) => s.family_workplace.find((x) => x.row === f && x.col === w)?.count ?? 0)
        const t = cells.reduce((a, b) => a + b, 0) || 1
        return [f, ...cells.map((n) => `${fmt(n)} (${pct(n / t)})`)]
      }) } },
    { id: 'family', title: 'Số tin theo ngành', height: rowsHeight(s.by_family.length),
      option: hbar(s.by_family, unlabelled), table: countTable(s.by_family, unlabelled, 'Ngành') },
    { id: 'country-family', title: 'Quốc gia × ngành', sub: `top ${countries.length} quốc gia, ${cfFamilies.length} ngành`, height: countries.length * 38 + 70,
      option: heatmap(s),
      table: { head: ['Quốc gia', ...cfFamilies], rows: countries.map((c) => [countryName(c),
        ...cfFamilies.map((f) => fmt(s.country_family.find((x) => x.row === c && x.col === f)?.count ?? 0))]) } },
    { id: 'salary-family', title: 'Khoảng lương theo ngành', sub: 'USD / năm · chấm: trung vị, thanh: 25–75%', height: rowsHeight(s.salary_by_family.length),
      option: salaryRanges(s),
      table: { head: ['Ngành', '25%', 'Trung vị', '75%', 'Số tin'], rows: s.salary_by_family.map((r) =>
        [r.key, `$${usdK(r.p25)}`, `$${usdK(r.median)}`, `$${usdK(r.p75)}`, fmt(r.n)]) } },
    { id: 'salary', title: 'Phân bố lương năm', sub: `USD · ${fmt(salaryCount)} tin`, height: rowsHeight(s.salary_by_family.length),
      option: columns(s.salary_usd), table: countTable(s.salary_usd, unlabelled, 'Khoảng lương') },
    { id: 'country', title: 'Top 15 quốc gia', height: rowsHeight(s.by_country.length),
      option: hbar(s.by_country, countryName), table: countTable(s.by_country, countryName, 'Quốc gia') },
    { id: 'company', title: 'Top 15 công ty', height: rowsHeight(s.top_companies.length),
      option: hbar(s.top_companies, unlabelled), table: countTable(s.top_companies, unlabelled, 'Công ty') },
  ]
})
</script>

<template>
  <div class="page">
    <div class="page-inner">
      <div v-if="error" class="notice error"><IconAlertTriangle :size="18" />{{ error }}</div>
      <div v-else-if="!stats" class="card skeleton"><i v-for="n in 8" :key="n" /></div>

      <template v-else>
        <!-- All KPIs in one card -->
        <section class="card kpis" aria-label="Chỉ số chính">
          <div v-for="k in kpis" :key="k.label" class="kpi">
            <span class="kpi-label">{{ k.label }}</span>
            <b class="kpi-value">{{ k.value }}</b>
            <svg v-if="k.spark" class="spark" viewBox="0 0 120 30" preserveAspectRatio="none" aria-hidden="true">
              <path :d="sparkPath(k.spark)" />
            </svg>
            <div v-else-if="k.meter != null" class="meter" aria-hidden="true"><i :style="{ width: `${k.meter * 100}%` }" /></div>
            <span class="kpi-note">{{ k.note }}</span>
          </div>
        </section>

        <div class="grid">
          <section v-for="c in charts" :key="c.id" class="card chart" :class="{ wide: c.wide }">
            <div class="chart-head">
              <h2>{{ c.title }} <small v-if="c.sub" class="muted">· {{ c.sub }}</small></h2>
              <div class="segmented" role="tablist" :aria-label="`Cách hiển thị: ${c.title}`">
                <button :class="{ active: !asTable[c.id] }" title="Biểu đồ" @click="asTable[c.id] = false"><IconChartBar :size="15" /></button>
                <button :class="{ active: asTable[c.id] }" title="Bảng" @click="asTable[c.id] = true"><IconTable :size="15" /></button>
              </div>
            </div>

            <div v-if="asTable[c.id]" class="table-wrap" :style="{ maxHeight: `${Math.max(c.height, 220)}px` }">
              <table class="data-table">
                <thead><tr><th v-for="(h, i) in c.table.head" :key="h" :class="{ num: i > 0 }">{{ h }}</th></tr></thead>
                <tbody>
                  <tr v-for="(r, ri) in c.table.rows" :key="ri"><td v-for="(v, i) in r" :key="i" :class="{ num: i > 0 }">{{ v }}</td></tr>
                </tbody>
              </table>
            </div>

            <!-- One whole split into a few parts: tall segmented bar, share printed on each block -->
            <div v-else-if="c.html === 'segments'" class="segments">
              <div class="seg-bar">
                <div v-for="g in segments" :key="g.key" class="seg" :style="{ flexGrow: g.share, background: g.color, color: inkOn(g.color) }"
                     :title="`${g.label}: ${fmt(g.count)} tin (${pct(g.share)})`">
                  <span v-if="g.share >= 0.07">{{ pct(g.share) }}</span>
                </div>
              </div>
              <ul class="seg-legend">
                <li v-for="g in segments" :key="g.key"><i :style="{ background: g.color }" />{{ g.label }} <span class="mono muted">{{ fmt(g.count) }}</span></li>
              </ul>
            </div>

            <EChart v-else-if="c.option" :option="c.option" :height="c.height" />
          </section>
        </div>
      </template>
    </div>
  </div>
</template>

<style scoped>
/* KPI card: one card, cells split by hairlines */
.kpis { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 0; padding: 0; }
.kpi { display: flex; flex-direction: column; gap: 4px; padding: 16px 20px; min-width: 0; }
.kpi + .kpi { border-left: 1px solid var(--app-border); }
.kpi-label { color: var(--app-text-muted); font-size: 12.5px; }
.kpi-value { font-size: 26px; font-weight: 600; color: var(--app-heading); line-height: 1.15; }
.kpi-note { color: var(--app-text-muted); font-size: 11.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.spark { width: 100%; height: 26px; margin: 2px 0; }
.spark path { fill: none; stroke: var(--app-primary); stroke-width: 1.6; vector-effect: non-scaling-stroke; stroke-linejoin: round; }
.meter { height: 6px; margin: 12px 0 8px; border-radius: 3px; background: var(--app-surface-2); overflow: hidden; }
.meter i { display: block; height: 100%; border-radius: 3px; background: var(--app-primary); }
@media (max-width: 1200px) {
  .kpis { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .kpi:nth-child(4) { border-left: 0; }
  .kpi:nth-child(n + 4) { border-top: 1px solid var(--app-border); }
}

.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
.chart.wide { grid-column: 1 / -1; }
.chart-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.chart-head h2 small { font-weight: 400; font-size: 12.5px; }
.chart-head .segmented button { padding: 4px 9px; display: grid; place-items: center; }
.table-wrap { background: var(--app-surface-2); overflow: auto; }

/* Tall segmented bar */
.segments { display: flex; flex-direction: column; justify-content: center; gap: 14px; min-height: 150px; }
.seg-bar { display: flex; gap: 2px; height: 44px; }
.seg { display: grid; place-items: center; min-width: 4px; font-size: 12.5px; font-weight: 600; font-family: 'JetBrains Mono', monospace; }
.seg:first-child { border-radius: 4px 0 0 4px; }
.seg:last-child { border-radius: 0 4px 4px 0; }
.seg-legend { list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; gap: 8px 18px; font-size: 12.5px; }
.seg-legend li { display: inline-flex; align-items: center; gap: 7px; }
.seg-legend i { width: 10px; height: 10px; border-radius: 2px; }

@media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
</style>
