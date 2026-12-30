<script setup lang="ts">
import { computed, nextTick, ref } from 'vue'
import { IconFileText, IconRefresh, IconUpload, IconAlertTriangle, IconArrowDown } from '@tabler/icons-vue'
import { api, type StepStatus, type StreamEvent } from '../api'
import FilterFields from '../components/FilterFields.vue'
import JobCard from '../components/JobCard.vue'
import PipelineDiagram from '../components/PipelineDiagram.vue'
import Pager from '../components/Pager.vue'
import { store, toast } from '../store'

const mode = ref<'file' | 'text'>(store.cvText && !store.cvFile ? 'text' : 'file')
const loading = ref(false)
const error = ref('')
const dragging = ref(false)
const fileInput = ref<HTMLInputElement>()
const showFlow = ref(store.flow.status !== 'done')
// results stay hidden after a run until the user asks for them, so the finished diagram can be read
const showResults = ref(store.flow.status === 'done')
const resultsEl = ref<HTMLElement>()
const MAX_MB = 5
const MIN_CHARS = 100
const RESULT_COUNT = 50 // the most the API gives (k ≤ 50), shown PAGE_SIZE at a time
const PAGE_SIZE = 10
const resultPage = ref(1)
const pagedItems = computed(() => store.result?.items.slice((resultPage.value - 1) * PAGE_SIZE, resultPage.value * PAGE_SIZE) ?? [])

// The mock's steps take milliseconds; each change is held briefly so the eye can follow it.
// The durations shown are the real ones measured on the server.
const HOLD: Record<Exclude<StepStatus, 'pending'>, number> = { running: 1100, done: 300, error: 0 }

const canSubmit = computed(() => (mode.value === 'file' ? !!store.cvFile : store.cvText.trim().length >= MIN_CHARS))
const flowNodes = computed(() => (store.flow.nodes.length ? store.flow.nodes : store.meta?.pipeline ?? []))

function pick(file: File | undefined | null) {
  if (!file) return
  if (!/\.(pdf|txt)$/i.test(file.name)) return toast('Only PDF or TXT files are accepted', true)
  if (file.size > MAX_MB * 1024 * 1024) return toast(`File is larger than ${MAX_MB} MB`, true)
  store.cvFile = file
}

function onDrop(e: DragEvent) {
  dragging.value = false
  pick(e.dataTransfer?.files[0])
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

async function submit() {
  loading.value = true
  error.value = ''
  store.result = null
  store.votes = {}
  store.flow.nodes = store.meta?.pipeline ?? []
  store.flow.states = {}
  store.flow.status = 'running'
  store.flow.modelVersion = store.meta?.model_version ?? ''
  showFlow.value = true
  showResults.value = false
  resultPage.value = 1

  // Events arrive as the server runs each step; they are played back in order.
  const queue: StreamEvent[] = []
  let wake: (() => void) | null = null
  let ended = false
  let streamError: Error | null = null
  const cv = mode.value === 'file' ? { file: store.cvFile } : { text: store.cvText }
  api
    .recommendStream(
      cv,
      store.filters,
      (e) => {
        queue.push(e)
        wake?.()
      },
      RESULT_COUNT,
    )
    .catch((e: Error) => (streamError = e))
    .finally(() => {
      ended = true
      wake?.()
    })

  for (;;) {
    if (!queue.length) {
      if (ended) break
      await new Promise<void>((r) => (wake = r))
      wake = null
      continue
    }
    const e = queue.shift()!
    if (e.event === 'plan') {
      store.flow.nodes = e.data.nodes
      store.flow.modelVersion = e.data.model_version
    } else if (e.event === 'step') {
      store.flow.states[e.data.id] = { status: e.data.status, ms: e.data.ms, detail: e.data.detail, facts: e.data.facts }
      await sleep(HOLD[e.data.status])
    } else if (e.event === 'result') {
      store.result = e.data
      store.flow.status = 'done'
    } else if (e.event === 'error') {
      error.value = e.data.message
      store.flow.status = 'error'
    }
  }
  if (store.flow.status === 'running') {
    store.flow.status = 'error'
    error.value = (streamError as Error | null)?.message ?? 'Connection dropped before results arrived'
  }
  loading.value = false
}

async function goToPage(page: number) {
  resultPage.value = page
  await nextTick()
  resultsEl.value?.scrollIntoView({ behavior: 'smooth', block: 'start' })
}

async function openResults() {
  showResults.value = true
  showFlow.value = false
  await nextTick()
  resultsEl.value?.scrollIntoView({ behavior: 'smooth', block: 'start' })
}

async function vote(jobId: string, value: 1 | -1) {
  if (!store.result) return
  const before = store.votes[jobId]
  store.votes[jobId] = value
  try {
    await api.feedback({ request_id: store.result.request_id, job_id: jobId, vote: value, model_version: store.result.model_version })
    toast('Feedback recorded')
  } catch (e) {
    if (before) store.votes[jobId] = before
    else delete store.votes[jobId]
    toast((e as Error).message, true)
  }
}

function reset() {
  store.result = null
  store.cvFile = null
  store.cvText = ''
  store.flow.states = {}
  store.flow.status = 'idle'
  showFlow.value = true
  showResults.value = false
  error.value = ''
}
</script>

<template>
  <div class="page">
    <div class="page-inner layout">
      <section class="card input-card">
        <div class="segmented block" role="tablist">
          <button :class="{ active: mode === 'file' }" role="tab" @click="mode = 'file'">Upload file</button>
          <button :class="{ active: mode === 'text' }" role="tab" @click="mode = 'text'">Paste text</button>
        </div>

        <div
          v-if="mode === 'file'"
          class="drop"
          :class="{ dragging, picked: store.cvFile }"
          role="button"
          tabindex="0"
          @click="fileInput?.click()"
          @keydown.enter.space.prevent="fileInput?.click()"
          @dragover.prevent="dragging = true"
          @dragleave="dragging = false"
          @drop.prevent="onDrop"
        >
          <input ref="fileInput" type="file" accept=".pdf,.txt" hidden @change="pick(($event.target as HTMLInputElement).files?.[0])" />
          <template v-if="store.cvFile">
            <IconFileText :size="30" :stroke-width="1.5" />
            <b class="file-name">{{ store.cvFile.name }}</b>
            <span class="muted small">{{ (store.cvFile.size / 1024).toFixed(0) }} KB · click or drop another file to replace</span>
          </template>
          <template v-else>
            <IconUpload :size="30" :stroke-width="1.5" />
            <span>Drop your CV here or <u>choose a file</u></span>
            <span class="muted small">PDF or TXT, up to {{ MAX_MB }} MB</span>
          </template>
        </div>

        <label v-else class="field-label"><span>CV text</span>
          <textarea v-model="store.cvText" class="textarea" rows="10" maxlength="50000" placeholder="Paste your CV text here…" />
          <small class="counter mono">{{ store.cvText.length.toLocaleString('en-US') }} characters</small>
        </label>

        <h2>Filters <small class="muted">(optional)</small></h2>
        <FilterFields v-model="store.filters" vertical />

        <button class="btn primary lg block" :disabled="!canSubmit || loading" @click="submit">
          {{ loading ? 'Matching…' : 'Find matching jobs' }}
        </button>
      </section>

      <section class="results">
        <div class="flow">
          <div v-if="store.flow.status === 'done' && store.result" class="flow-bar">
            <button v-if="!showResults" class="btn primary" @click="openResults">
              <IconArrowDown :size="16" /> View results · {{ store.result.items.length }} jobs
            </button>
            <button v-else class="btn ghost sm" @click="showFlow = !showFlow">
              {{ showFlow ? 'Hide pipeline' : 'Show pipeline details' }}
            </button>
          </div>
          <!-- once the results are open the diagram is hidden; "Show pipeline details" brings it back -->
          <PipelineDiagram
            v-if="!showResults || showFlow"
            :nodes="flowNodes"
            :states="store.flow.states"
            :model-version="store.flow.modelVersion || store.meta?.model_version"
          />
        </div>

        <div v-if="error" class="notice error"><IconAlertTriangle :size="18" />{{ error }}</div>

        <div v-if="store.result && showResults" ref="resultsEl" class="results-list">
          <div class="card summary">
            <div class="summary-head">
              <div>
                <div class="muted small">Job family predicted from CV</div>
                <div class="family">{{ store.result.predicted_family ?? 'Undetermined' }}</div>
              </div>
              <button class="btn ghost sm" @click="reset"><IconRefresh :size="15" /> Start over</button>
            </div>
            <div v-if="store.result.cv_skills.length" class="skills">
              <span class="muted small">Skills found</span>
              <span v-for="s in store.result.cv_skills" :key="s" class="tag">{{ s }}</span>
            </div>
            <div v-for="w in store.result.warnings" :key="w" class="notice"><IconAlertTriangle :size="18" />{{ w }}</div>
          </div>

          <div v-if="!store.result.items.length" class="state">No jobs match the filters. Try removing some filters.</div>
          <template v-else>
            <p class="muted small count">
              {{ store.result.items.length }} matches · showing {{ (resultPage - 1) * PAGE_SIZE + 1 }}–{{ Math.min(resultPage * PAGE_SIZE, store.result.items.length) }} · model <span class="mono">{{ store.result.model_version }}</span>
            </p>
            <JobCard
              v-for="item in pagedItems"
              :key="item.job.job_id"
              :job="item.job"
              :score="item.score"
              :reason="item.reason"
              :matched-skills="item.matched_skills"
              :vote="store.votes[item.job.job_id]"
              show-feedback
              @vote="(v) => vote(item.job.job_id, v)"
            />
            <Pager :model-value="resultPage" :total="store.result.items.length" :page-size="PAGE_SIZE" @update:model-value="goToPage" />
          </template>
        </div>
      </section>
    </div>
  </div>
</template>

<style scoped>
.layout { display: grid; grid-template-columns: 340px minmax(0, 1fr); gap: 16px; align-items: start; }
/* sticky, so it can be taller than the screen: it scrolls on its own (header 48 + page padding top 16 + gap 16) */
.input-card { position: sticky; top: 0; max-height: calc(100dvh - 80px); overflow-y: auto; overscroll-behavior: contain; scrollbar-width: thin; }
.drop {
  display: flex; flex-direction: column; align-items: center; gap: 6px; padding: 26px 14px; text-align: center;
  border: 1.5px dashed var(--app-border-strong); border-radius: var(--radius-lg); background: var(--app-surface-2);
  color: var(--app-text-secondary); font-size: 14px; cursor: pointer;
}
:root[data-theme='dark'] .drop { border-color: #3a3a3a; }
.drop:hover, .drop.dragging { background: var(--app-surface-hover); color: var(--app-text); }
.drop.picked { border-style: solid; }
.file-name { color: var(--app-text); word-break: break-all; }
.counter { align-self: flex-end; color: var(--app-text-muted); font-weight: 400; }
.input-card h2 { margin-top: 2px; }
.input-card h2 small { font-weight: 400; font-size: 12.5px; }
.results { display: flex; flex-direction: column; gap: 8px; min-width: 0; }
.flow { display: flex; flex-direction: column; gap: 8px; }
.flow-bar { display: flex; justify-content: flex-end; }
.results-list { display: flex; flex-direction: column; gap: 8px; scroll-margin-top: 8px; }
.summary { gap: 12px; }
.summary-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; }
.family { font-size: 19px; font-weight: 700; color: var(--app-heading); margin-top: 2px; }
.skills { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
.skills .muted { margin-right: 4px; }
.count { margin: 4px 0 0; }
@media (max-width: 900px) {
  .layout { grid-template-columns: 1fr; }
  .input-card { position: static; max-height: none; overflow: visible; }
}
</style>
