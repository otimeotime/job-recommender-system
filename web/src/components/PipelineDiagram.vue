<script setup lang="ts">
// Live diagram of the recommendation pipeline, drawn like the hub's connection map
// ("Connection map" in the Intake (Tiep nhan thong tin) project): node cards on a dotted canvas, joined by dashed
// bezier wires; the wire carrying data right now glows and has particles running along it.
// Lanes: web steps before the model, the model's own steps (swappable), web steps after.
import { computed, onBeforeUnmount, onMounted, ref, watch, type Component } from 'vue'
import {
  IconArrowRight, IconBinaryTree, IconCheck, IconDatabaseExport, IconFileImport, IconFileText, IconFilter,
  IconListNumbers, IconShieldLock, IconSparkles, IconTags, IconTarget, IconX, IconCpu,
  IconTransform, IconWand, IconCopy, IconAdjustmentsHorizontal, IconTag, IconChecklist,
  IconDatabaseImport, IconBuildingWarehouse,
} from '@tabler/icons-vue'
import type { NodeState, PipelineNode } from '../api'

const props = withDefaults(defineProps<{
  nodes: PipelineNode[]
  states: Record<string, NodeState>
  modelVersion?: string
  compact?: boolean
  // lane titles by group; default: the recommender's web / model / web lanes
  laneTitles?: Record<string, string>
  // the group drawn as a tinted frame (default "model"), with `modelVersion` as its note
  focus?: string
  // fill the screen height (the recommend page); false keeps rows at their minimum gap
  fill?: boolean
}>(), { fill: true }) // a boolean prop left out would otherwise be false
const focusGroup = computed(() => props.focus ?? 'model')

const ICONS: Record<string, Component> = {
  receive: IconFileImport, extract: IconFileText, pii: IconShieldLock, family: IconTarget, skills: IconTags,
  retrieve: IconFilter, score: IconListNumbers, diversify: IconBinaryTree, save: IconDatabaseExport, model: IconCpu,
  // steps of the hybrid model (recommender/hybrid/online.py)
  words: IconTags, meaning: IconSparkles, titles: IconTarget,
  // employer postings (api/ingest.py)
  unify: IconTransform, clean: IconWand, filter: IconFilter, dedup: IconCopy, normalize: IconAdjustmentsHorizontal,
  label: IconTag, finalize: IconChecklist, load: IconDatabaseImport, warehouse: IconBuildingWarehouse,
}
const iconOf = (id: string) => ICONS[id] ?? IconSparkles

const state = (id: string): NodeState => props.states[id] ?? { status: 'pending' }
const fmtMs = (ms?: number) =>
  ms == null ? '' : ms < 0.05 ? '<0.1 ms' : ms < 10 ? `${ms.toLocaleString('en-US', { maximumFractionDigits: 1 })} ms` : `${Math.round(ms).toLocaleString('en-US')} ms`
const STATUS_TEXT = { pending: 'Pending', running: 'Running…', done: 'Done', error: 'Error' }

// ── Layout: top to bottom, one row (lane) per run of same-group nodes; cards left to right ──
const CARD_H = 92
const COL_GAP = 36 // between cards in a row
const MIN_LANE_GAP = 74 // between rows: room for the lane title and the wire down to the next row
const FRAME_TOP = 34 // lane frame starts this far above its cards (title line)
const FRAME_BOTTOM = 10
const PAGE_CHROME = 96 // app header 48 + page padding 16 + 32: the diagram fills the rest of the screen
const MIN_CARD_W = 180
const MAX_CARD_W = 280
const PAD = 22
const HEAD = 58 // first lane title + summary chip

const canvas = ref<HTMLElement>()
const width = ref(0)
const viewH = ref(window.innerHeight)

const lanes = computed(() => {
  const out: { group: PipelineNode['group']; nodes: PipelineNode[]; title: string }[] = []
  for (const n of props.nodes) {
    const last = out[out.length - 1]
    if (last && last.group === n.group) last.nodes.push(n)
    else out.push({ group: n.group, nodes: [n], title: '' })
  }
  out.forEach((l, i) => (l.title = props.laneTitles?.[l.group] ?? (l.group === 'model' ? 'Model' : i === 0 ? 'Web · in' : 'Web · out')))
  return out
})
const maxCols = computed(() => Math.max(1, ...lanes.value.map((l) => l.nodes.length)))

// cards widen so the longest row fills the canvas; below MIN_CARD_W the whole stage scales down instead
const cardW = computed(() => {
  const n = maxCols.value
  const fit = (width.value - PAD * 2 - (n - 1) * COL_GAP) / n
  return Math.round(Math.min(MAX_CARD_W, Math.max(MIN_CARD_W, fit || MIN_CARD_W)))
})
const rowW = (n: number) => n * cardW.value + (n - 1) * COL_GAP

// rows spread out to fill the screen height, never closer than MIN_LANE_GAP
const laneGap = computed(() => {
  const rows = lanes.value.length
  if (rows < 2 || props.fill === false) return MIN_LANE_GAP
  const avail = (viewH.value - PAGE_CHROME) / scale.value
  return Math.max(MIN_LANE_GAP, Math.floor((avail - HEAD - PAD - rows * CARD_H) / (rows - 1)))
})

const positions = computed(() => {
  const pos: Record<string, { x: number; y: number }> = {}
  lanes.value.forEach((lane, li) => {
    const y = HEAD + li * (CARD_H + laneGap.value)
    const x0 = PAD + (rowW(maxCols.value) - rowW(lane.nodes.length)) / 2 // shorter rows are centred
    lane.nodes.forEach((n, ni) => (pos[n.id] = { x: x0 + ni * (cardW.value + COL_GAP), y }))
  })
  return pos
})

const stageW = computed(() => PAD * 2 + rowW(maxCols.value))
const size = computed(() => {
  const rows = lanes.value.length
  return { w: stageW.value, h: HEAD + rows * CARD_H + Math.max(0, rows - 1) * laneGap.value + PAD }
})

// Wires between consecutive nodes: across inside a row (right edge → left edge). Between rows the
// wire runs straight down, block to block: bottom centre of one lane frame → top centre of the next.
const wires = computed(() =>
  props.nodes.slice(1).map((n, i) => {
    const from = props.nodes[i]
    const a = positions.value[from.id]
    const b = positions.value[n.id]
    const w = cardW.value
    let d: string
    if (a.y === b.y) {
      const y = a.y + CARD_H / 2
      d = `M ${a.x + w} ${y} L ${b.x} ${y}`
    } else {
      const x = stageW.value / 2 // rows are centred, so their frames share this centre line
      d = `M ${x} ${a.y + CARD_H + FRAME_BOTTOM} L ${x} ${b.y - FRAME_TOP}`
    }
    const sa = state(from.id).status
    const sb = state(n.id).status
    const status = sb === 'running' && sa === 'done' ? 'active' : sa === 'done' && sb !== 'pending' ? 'done' : sb === 'error' ? 'bad' : 'idle'
    return { key: `${from.id}-${n.id}`, id: `wire-${from.id}-${n.id}`, d, status }
  }),
)

const laneBoxes = computed(() =>
  lanes.value.map((lane) => {
    const p = positions.value[lane.nodes[0].id]
    return { ...lane, x: p.x - 10, y: p.y - FRAME_TOP, w: rowW(lane.nodes.length) + 20, h: FRAME_TOP + CARD_H + FRAME_BOTTOM }
  }),
)

const counts = computed(() => {
  const c = { done: 0, running: 0, pending: 0, error: 0 }
  for (const n of props.nodes) c[state(n.id).status]++
  return c
})
const total = computed(() => props.nodes.reduce((s, n) => s + (state(n.id).ms ?? 0), 0))

// ── Fit the canvas to its container (like the hub's "fit to frame"), never above 100% ──
let observer: ResizeObserver | null = null
const onResize = () => (viewH.value = window.innerHeight)
onMounted(() => {
  observer = new ResizeObserver(([e]) => (width.value = e.contentRect.width))
  if (canvas.value) observer.observe(canvas.value)
  window.addEventListener('resize', onResize)
})
onBeforeUnmount(() => {
  observer?.disconnect()
  window.removeEventListener('resize', onResize)
})
// scale depends on width only (stageW), so the height fit above cannot feed back into it
const scale = computed(() => (width.value ? Math.min(1, width.value / stageW.value) : 1))
const offsetX = computed(() => Math.max(0, (width.value - stageW.value * scale.value) / 2))

const hovered = ref<string | null>(null)
// the hover card opens upward in the last row and leans left on the right half, so it stays on the canvas
const tipUp = (id: string) => lanes.value.length > 1 && lanes.value[lanes.value.length - 1].nodes.some((n) => n.id === id)
const tipRight = (id: string) => positions.value[id].x + cardW.value / 2 > stageW.value / 2
const lastId = computed(() => props.nodes[props.nodes.length - 1]?.id)

// ── Popup: a click on a card shows what the step read, how it works and what it produced ──
const opened = ref<string | null>(null)
const openedNode = computed(() => props.nodes.find((n) => n.id === opened.value))
const openedState = computed(() => (opened.value ? state(opened.value) : null))
const openedIndex = computed(() => props.nodes.findIndex((n) => n.id === opened.value))
function open(id: string) {
  hovered.value = null
  opened.value = id
}
const close = () => (opened.value = null)
// arrows step through the cards while the popup is open
function step(by: number) {
  const next = props.nodes[openedIndex.value + by]
  if (next) opened.value = next.id
}
function onKey(e: KeyboardEvent) {
  if (!opened.value) return
  if (e.key === 'Escape') close()
  else if (e.key === 'ArrowRight') step(1)
  else if (e.key === 'ArrowLeft') step(-1)
}
watch(opened, (id) => (id ? window.addEventListener('keydown', onKey) : window.removeEventListener('keydown', onKey)))
onBeforeUnmount(() => window.removeEventListener('keydown', onKey))
</script>

<template>
  <!-- Compact: one line of chips, used once results are shown -->
  <ol v-if="compact" class="strip" aria-label="Processing steps">
    <template v-for="n in nodes" :key="n.id">
      <li class="chip" :class="[state(n.id).status, n.group]" :title="`${state(n.id).detail || n.label} · click for details`"
          role="button" tabindex="0" @click="open(n.id)" @keydown.enter="open(n.id)">
        <span class="sd" />
        {{ n.label }}
        <span v-if="state(n.id).ms != null" class="mono ms">{{ fmtMs(state(n.id).ms) }}</span>
      </li>
      <IconArrowRight v-if="n.id !== lastId" :size="13" class="arrow" aria-hidden="true" />
    </template>
  </ol>

  <!-- Full: canvas with node cards and wires -->
  <section v-else ref="canvas" class="ws" :style="{ height: `${size.h * scale}px` }" aria-label="Processing diagram">
    <div
      class="stage"
      :style="{ width: `${size.w}px`, height: `${size.h}px`, transform: `translate(${offsetX}px, 0) scale(${scale})` }"
    >
      <!-- Lane frames: the model lane is the part that the real model replaces -->
      <div
        v-for="(l, i) in laneBoxes"
        :key="i"
        class="lane"
        :class="{ focus: l.group === focusGroup }"
        :style="{ left: `${l.x}px`, top: `${l.y}px`, width: `${l.w}px`, height: `${l.h}px` }"
      >
        <span class="lane-title">{{ l.title }}</span>
        <span v-if="l.group === focusGroup && modelVersion" class="lane-sub mono">{{ modelVersion }}</span>
      </div>

      <svg class="links" :viewBox="`0 0 ${size.w} ${size.h}`" :width="size.w" :height="size.h">
        <defs>
          <filter id="pipe-soft" filterUnits="userSpaceOnUse" x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="4.5" />
          </filter>
        </defs>
        <g v-for="w in wires" :key="w.key" :class="{ dim: hovered && !w.key.split('-').includes(hovered) }">
          <template v-if="w.status === 'active'">
            <path class="band" :d="w.d" filter="url(#pipe-soft)" />
            <path :id="w.id" class="track" :d="w.d" />
            <circle v-for="p in 6" :key="p" :r="p % 3 === 0 ? 2.1 : 1.6" :class="p % 2 ? 'p1' : 'p2'">
              <animateMotion :dur="`${0.9 + (p % 3) * 0.25}s`" :begin="`${-p * 0.17}s`" repeatCount="indefinite">
                <mpath :href="`#${w.id}`" />
              </animateMotion>
            </circle>
          </template>
          <path v-else :d="w.d" :class="w.status" />
        </g>
      </svg>

      <div
        v-for="n in nodes"
        :key="n.id"
        class="node-card"
        :class="[state(n.id).status, { focus: n.group === focusGroup, dim: hovered && hovered !== n.id }]"
        :style="{ left: `${positions[n.id].x}px`, top: `${positions[n.id].y}px`, width: `${cardW}px`, height: `${CARD_H}px` }"
        role="button"
        tabindex="0"
        :aria-label="`${n.label}: ${STATUS_TEXT[state(n.id).status]}. Open details`"
        @mouseenter="hovered = n.id"
        @mouseleave="hovered = null"
        @click="open(n.id)"
        @keydown.enter="open(n.id)"
      >
        <div class="card-head">
          <span class="card-ico"><component :is="iconOf(n.id)" :size="17" :stroke-width="1.7" /></span>
          <b class="card-title">{{ n.label }}</b>
        </div>
        <div class="card-status">
          <span class="sd">
            <IconCheck v-if="state(n.id).status === 'done'" :size="7" :stroke-width="4" />
            <IconX v-else-if="state(n.id).status === 'error'" :size="7" :stroke-width="4" />
          </span>
          {{ STATUS_TEXT[state(n.id).status] }}
          <span v-if="state(n.id).ms != null" class="mono ms">{{ fmtMs(state(n.id).ms) }}</span>
        </div>
        <!-- the step's result is not on the card: hover shows it -->

        <!-- Hover: what the step does, then everything it produced -->
        <div v-if="hovered === n.id" class="tip" :class="{ up: tipUp(n.id), right: tipRight(n.id) }">
          <div class="tip-head">
            <b>{{ n.label }}</b>
            <span class="tip-status" :class="state(n.id).status">
              {{ STATUS_TEXT[state(n.id).status] }}<template v-if="state(n.id).ms != null"> · {{ fmtMs(state(n.id).ms) }}</template>
            </span>
          </div>
          <p v-if="n.hint" class="tip-hint">{{ n.hint }}</p>
          <dl v-if="state(n.id).facts?.length" class="tip-facts">
            <template v-for="([k, v], i) in state(n.id).facts" :key="i">
              <dt>{{ k }}</dt>
              <dd>{{ v }}</dd>
            </template>
          </dl>
          <p v-else-if="state(n.id).detail" class="tip-detail">{{ state(n.id).detail }}</p>
          <p v-else-if="state(n.id).status === 'pending'" class="tip-empty">Not run yet. Results appear here when this step finishes.</p>
          <p class="tip-more">Click for full details</p>
        </div>
      </div>
    </div>

    <!-- Top right: summary, like the hub's status chip -->
    <div class="ws-chip">
      <span><i class="d done" />{{ counts.done }} done</span>
      <span v-if="counts.running"><i class="d running" />{{ counts.running }} running</span>
      <span v-if="counts.error"><i class="d error" />{{ counts.error }} error</span>
      <span v-if="counts.pending"><i class="d pending" />{{ counts.pending }} pending</span>
      <span v-if="total" class="mono">{{ fmtMs(total) }}</span>
    </div>
  </section>

  <!-- Popup of one step: what it read, how it works, what it produced -->
  <Teleport to="body">
    <div v-if="openedNode && openedState" class="modal-back" @click.self="close">
      <section class="modal" role="dialog" aria-modal="true" :aria-label="`Step details: ${openedNode.label}`">
        <header class="m-head">
          <span class="card-ico"><component :is="iconOf(openedNode.id)" :size="18" :stroke-width="1.7" /></span>
          <div class="m-title">
            <span class="m-kicker">Step {{ openedIndex + 1 }} of {{ nodes.length }}</span>
            <b>{{ openedNode.label }}</b>
          </div>
          <span class="tip-status" :class="openedState.status">
            {{ STATUS_TEXT[openedState.status] }}<template v-if="openedState.ms != null"> · {{ fmtMs(openedState.ms) }}</template>
          </span>
          <button class="m-x" aria-label="Close" @click="close"><IconX :size="18" /></button>
        </header>

        <div class="m-body">
          <p v-if="openedState.status === 'pending'" class="tip-empty">
            This step has not run yet. Upload a CV and run the pipeline; its input and result appear here.
          </p>
          <p v-else-if="openedState.status === 'running'" class="tip-empty">Running… the result appears when the step finishes.</p>

          <div class="m-section">
            <h3><span class="m-num">1</span>What it read</h3>
            <dl v-if="openedState.input?.length" class="m-facts">
              <template v-for="([k, v], i) in openedState.input" :key="i"><dt>{{ k }}</dt><dd>{{ v }}</dd></template>
            </dl>
            <p v-else class="muted">{{ openedIndex > 0 ? `The result of "${nodes[openedIndex - 1].label}".` : 'The CV sent from the form.' }}</p>
          </div>

          <div class="m-section">
            <h3><span class="m-num">2</span>What it did</h3>
            <ol v-if="openedState.how?.length" class="m-how">
              <li v-for="(line, i) in openedState.how" :key="i">{{ line }}</li>
            </ol>
            <p v-else>{{ openedNode.hint || 'No description for this step.' }}</p>
          </div>

          <div class="m-section">
            <h3><span class="m-num">3</span>Result</h3>
            <p v-if="openedState.status === 'error'" class="m-error">{{ openedState.detail || 'The step failed.' }}</p>
            <template v-else>
              <p v-if="openedState.detail" class="m-detail">{{ openedState.detail }}</p>
              <dl v-if="(openedState.output ?? openedState.facts)?.length" class="m-facts">
                <template v-for="([k, v], i) in openedState.output ?? openedState.facts" :key="i"><dt>{{ k }}</dt><dd>{{ v }}</dd></template>
              </dl>
              <p v-else-if="!openedState.detail" class="muted">Nothing yet.</p>
            </template>
          </div>

          <div v-if="openedState.text" class="m-section">
            <h4>{{ openedState.text.label }}</h4>
            <pre class="m-text">{{ openedState.text.body }}</pre>
          </div>

          <div v-for="t in openedState.tables ?? []" :key="t.label" class="m-section">
            <h4>{{ t.label }}</h4>
            <div class="m-table-wrap">
              <table class="m-table">
                <thead><tr><th v-for="h in t.head" :key="h">{{ h }}</th></tr></thead>
                <tbody><tr v-for="(r, i) in t.rows" :key="i"><td v-for="(v, j) in r" :key="j">{{ v }}</td></tr></tbody>
              </table>
            </div>
          </div>
        </div>

        <footer class="m-foot">
          <button class="btn ghost sm" :disabled="openedIndex <= 0" @click="step(-1)">← {{ nodes[openedIndex - 1]?.label ?? 'Previous' }}</button>
          <button class="btn ghost sm" :disabled="openedIndex >= nodes.length - 1" @click="step(1)">{{ nodes[openedIndex + 1]?.label ?? 'Next' }} →</button>
        </footer>
      </section>
    </div>
  </Teleport>
</template>

<style scoped>
/* Same canvas look as the hub's connection map */
.ws {
  --green: var(--app-success);
  --red: var(--app-danger);
  --grey: var(--app-text-muted);
  --ws-dot: color-mix(in srgb, var(--app-text) 16%, transparent);
  --ws-card: var(--app-surface-2);
  --ws-bg: #ffffff; /* light: white dotted canvas, white cards lifted by their shadow */
  --ws-edge: color-mix(in srgb, var(--app-text) 16%, transparent);
  --ws-edge-strong: color-mix(in srgb, var(--app-text) 38%, transparent);
  position: relative;
  border-radius: 6px;
  background-color: var(--ws-bg);
  background-image: radial-gradient(circle, var(--ws-dot) 1px, transparent 1.3px);
  background-size: 22px 22px;
  overflow: hidden;
}
:root[data-theme='dark'] .ws { --ws-bg: #0a0a0a; --ws-card: #262626; } /* dark: near-black canvas, cards clearly lifted */
.stage { position: absolute; top: 0; left: 0; transform-origin: 0 0; }

/* Lanes */
.lane { position: absolute; border-radius: 6px; pointer-events: none; }
.lane.focus { background: color-mix(in srgb, var(--app-text) 3%, transparent); }
.lane-title {
  position: absolute; top: 9px; left: 12px; font-size: 11px; font-weight: 700; letter-spacing: 0.6px;
  text-transform: uppercase; color: var(--app-text-muted);
}
.lane.focus .lane-title { color: var(--app-heading); }
.lane-sub { position: absolute; top: 8px; right: 12px; font-size: 11px; color: var(--app-text-muted); }

/* Wires */
.links { position: absolute; inset: 0; overflow: visible; }
.links path { fill: none; stroke: var(--ws-edge-strong); stroke-width: 1.5; stroke-dasharray: 4 5; transition: stroke 0.2s, opacity 0.15s; }
.links path.done { stroke: color-mix(in srgb, var(--green) 60%, transparent); }
.links path.bad { stroke: color-mix(in srgb, var(--red) 55%, transparent); }
.links path.band { stroke: #7c3aed; stroke-opacity: 0.26; stroke-width: 16; stroke-dasharray: none; stroke-linecap: butt; }
.links path.track { stroke: none; }
.links circle.p1 { fill: #b46cf5; }
.links circle.p2 { fill: #4f8df7; }
.dim { opacity: 0.3; }

/* Node cards */
.node-card {
  --c: var(--grey);
  position: absolute; z-index: 1; display: flex; flex-direction: column;
  padding: 12px 14px; border-radius: 5px; background: var(--ws-card);
  box-shadow: 0 6px 18px rgba(0, 0, 0, 0.45);
  transition: opacity 0.15s, background-color 0.15s, box-shadow 0.2s;
}
:root:not([data-theme='dark']) .node-card { background: var(--app-surface); box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1), 0 6px 18px rgba(0, 0, 0, 0.1); }
.node-card:hover { background: color-mix(in srgb, var(--ws-card) 88%, var(--app-text)); }
.node-card.done { --c: var(--green); }
.node-card.error { --c: var(--red); }
/* no borders: the running card is told apart by a lighter fill and its pulsing dot */
.node-card.running { --c: var(--app-heading); background: color-mix(in srgb, var(--ws-card) 80%, var(--app-text)); }
/* waiting cards stay readable: only their title and icon step back */
.node-card.pending .card-title { color: var(--app-text); }
.node-card.pending .card-ico { color: var(--app-text-muted); }
.node-card.pending.dim, .node-card.dim { opacity: 0.3; }
.node-card:hover { z-index: 6; }
.card-head { display: flex; align-items: center; gap: 10px; height: 34px; }
.card-ico {
  flex: none; width: 30px; height: 30px; display: grid; place-items: center; border-radius: 4px;
  background: color-mix(in srgb, var(--app-text) 12%, transparent); color: var(--app-heading);
}
.node-card.focus .card-ico { background: color-mix(in srgb, var(--app-primary) 16%, transparent); }
.card-title {
  min-width: 0; font-size: 14px; line-height: 1.2; font-weight: 600; color: var(--app-heading);
  display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2; line-clamp: 2; overflow: hidden;
}
.card-status {
  display: flex; align-items: center; gap: 8px; margin-top: 10px; font-size: 12px;
  color: color-mix(in srgb, var(--c) 88%, transparent);
}
.card-status .ms { margin-left: auto; font-size: 11.5px; color: var(--app-text-secondary); }
.sd {
  width: 9px; height: 9px; flex: none; margin-left: 2px; display: grid; place-items: center; border-radius: 50%;
  background: var(--c); color: var(--app-surface); box-shadow: 0 0 0 3px color-mix(in srgb, var(--c) 18%, transparent);
}
.node-card.running .sd { animation: ping 1s ease-in-out infinite; }
@keyframes ping { 50% { box-shadow: 0 0 0 6px color-mix(in srgb, var(--c) 0%, transparent); } }
.card-detail {
  margin-top: 6px; font-size: 12px; line-height: 1.35; color: var(--app-text);
  display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2; line-clamp: 2; overflow: hidden;
  animation: detail-in 0.35s ease-out;
}
.node-card.running .card-detail { color: var(--app-text-muted); }
@keyframes detail-in { from { opacity: 0; transform: translateY(3px); } }
.tip {
  position: absolute; top: calc(100% + 8px); left: 0; z-index: 7; width: 360px; display: flex; flex-direction: column; gap: 8px;
  padding: 12px 14px; background: var(--app-bg); border-radius: 6px; box-shadow: 0 12px 28px rgba(0, 0, 0, 0.5);
  font-size: 12.5px; line-height: 1.45; color: var(--app-text); pointer-events: none; cursor: default;
}
.tip.up { top: auto; bottom: calc(100% + 8px); }
.tip.right { left: auto; right: 0; }
.tip p { margin: 0; }
.tip-head { display: flex; align-items: baseline; justify-content: space-between; gap: 10px; }
.tip-head b { font-size: 13.5px; color: var(--app-heading); }
.tip-status { font-size: 12px; color: var(--app-text-muted); white-space: nowrap; }
.tip-status.done { color: var(--app-success); }
.tip-status.error { color: var(--app-danger); }
.tip-hint { color: var(--app-text-muted); }
.tip-facts { margin: 0; display: grid; grid-template-columns: max-content 1fr; gap: 5px 12px; padding-top: 8px; border-top: 1px solid var(--ws-edge); }
.tip-facts dt { color: var(--app-text-muted); white-space: nowrap; }
.tip-facts dd { margin: 0; color: var(--app-text); word-break: break-word; }
.tip-detail { color: var(--app-text); }
.tip-empty { color: var(--app-text-muted); font-style: italic; }
.tip-more { color: var(--app-text-muted); font-size: 11.5px; padding-top: 6px; border-top: 1px solid var(--ws-edge); }
.node-card, .chip { cursor: pointer; }
.node-card:focus-visible, .chip:focus-visible { outline: 2px solid var(--app-primary); outline-offset: 2px; }

/* Popup */
.modal-back {
  position: fixed; inset: 0; z-index: 100; display: grid; place-items: center; padding: 24px;
  background: rgba(0, 0, 0, 0.55); animation: fade 0.15s ease-out;
}
@keyframes fade { from { opacity: 0; } }
.modal {
  width: min(780px, 100%); max-height: calc(100vh - 48px); display: flex; flex-direction: column;
  background: var(--app-surface); color: var(--app-text); border-radius: 8px;
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.5); animation: rise 0.18s ease-out;
}
@keyframes rise { from { opacity: 0; transform: translateY(8px); } }
.m-head { display: flex; align-items: center; gap: 12px; padding: 16px 18px; border-bottom: 1px solid var(--app-border, rgba(128,128,128,.2)); }
.m-head .card-ico { width: 34px; height: 34px; }
.m-title { display: flex; flex-direction: column; min-width: 0; flex: 1; }
.m-kicker { font-size: 11px; letter-spacing: 0.5px; text-transform: uppercase; color: var(--app-text-muted); }
.m-title b { font-size: 16px; color: var(--app-heading); }
.m-x { display: grid; place-items: center; width: 30px; height: 30px; border: 0; border-radius: 4px; background: transparent; color: var(--app-text-muted); cursor: pointer; }
.m-x:hover { background: color-mix(in srgb, var(--app-text) 10%, transparent); color: var(--app-heading); }
.m-body { overflow: auto; padding: 6px 18px 16px; display: flex; flex-direction: column; }
.m-section { padding: 12px 0; border-bottom: 1px solid color-mix(in srgb, var(--app-text) 8%, transparent); font-size: 13.5px; line-height: 1.5; }
.m-section:last-child { border-bottom: 0; }
.m-section p { margin: 0; }
.m-section h3 { display: flex; align-items: center; gap: 8px; margin: 0 0 8px; font-size: 13px; color: var(--app-heading); }
.m-section h4 { margin: 0 0 8px; font-size: 12.5px; color: var(--app-text-muted); font-weight: 600; }
.m-num {
  width: 20px; height: 20px; display: grid; place-items: center; border-radius: 50%; font-size: 11px;
  background: color-mix(in srgb, var(--app-primary) 18%, transparent); color: var(--app-heading);
}
.m-how { margin: 0; padding-left: 20px; display: flex; flex-direction: column; gap: 6px; }
.m-how li::marker { color: var(--app-text-muted); font-variant-numeric: tabular-nums; }
.m-facts { margin: 0; display: grid; grid-template-columns: max-content 1fr; gap: 6px 16px; }
.m-facts dt { color: var(--app-text-muted); }
.m-facts dd { margin: 0; word-break: break-word; }
.m-detail { font-weight: 600; color: var(--app-heading); margin-bottom: 8px !important; }
.m-error { color: var(--app-danger); }
.m-text {
  margin: 0; max-height: 240px; overflow: auto; padding: 10px 12px; border-radius: 6px; white-space: pre-wrap; word-break: break-word;
  background: color-mix(in srgb, var(--app-text) 6%, transparent); font-size: 12px; line-height: 1.5;
}
.m-table-wrap { overflow: auto; max-height: 300px; }
.m-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
.m-table th { text-align: left; font-weight: 600; color: var(--app-text-muted); padding: 6px 8px; border-bottom: 1px solid color-mix(in srgb, var(--app-text) 14%, transparent); position: sticky; top: 0; background: var(--app-surface); }
.m-table td { padding: 6px 8px; border-bottom: 1px solid color-mix(in srgb, var(--app-text) 6%, transparent); }
.m-table td { font-variant-numeric: tabular-nums; }
.m-foot { display: flex; justify-content: space-between; gap: 8px; padding: 12px 18px; border-top: 1px solid color-mix(in srgb, var(--app-text) 8%, transparent); }

/* Summary chip */
.ws-chip {
  position: absolute; top: 12px; right: 12px; z-index: 6; display: flex; gap: 14px; padding: 6px 12px;
  border-radius: 4px; background: var(--ws-card); font-size: 12px; color: var(--app-text);
}
.ws-chip span { display: inline-flex; align-items: center; gap: 7px; }
.d { width: 7px; height: 7px; border-radius: 50%; }
.d.done { background: var(--green); }
.d.running { background: var(--app-heading); }
.d.error { background: var(--red); }
.d.pending { background: var(--grey); }

/* ── Compact strip ── */
.strip { list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; align-items: center; gap: 6px 4px; }
.chip {
  --c: var(--app-text-muted);
  display: inline-flex; align-items: center; gap: 7px; padding: 4px 10px; border-radius: 4px;
  background: var(--app-surface-2); font-size: 12px; font-weight: 500; color: var(--app-text);
}
.chip.done { --c: var(--app-success); }
.chip.error { --c: var(--app-danger); }
.chip .sd { width: 7px; height: 7px; }
.chip .ms { font-size: 11px; color: var(--app-text-muted); }
.arrow { color: var(--app-text-muted); }

@media (prefers-reduced-motion: reduce) {
  .node-card.running .sd { animation: none; }
  .links circle { display: none; }
}
</style>
