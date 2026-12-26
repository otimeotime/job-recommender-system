// State shared between pages: dropdown values, theme, sidebar, toast, and the last
// recommendation so that going to a job's page and back does not lose the results.
import { reactive, watch } from 'vue'
import { api, type Filters, type Meta, type NodeState, type PipelineNode, type RecommendResponse } from './api'

export type Theme = 'light' | 'dark'

function initialTheme(): Theme {
  try {
    const saved = localStorage.getItem('theme')
    if (saved === 'light' || saved === 'dark') return saved
  } catch {
    /* localStorage blocked */
  }
  return 'dark'
}

export const store = reactive({
  meta: null as Meta | null,
  metaError: '',
  theme: initialTheme(),
  sidebarOpen: false,
  toast: null as { text: string; error: boolean } | null,
  cvText: '',
  cvFile: null as File | null,
  filters: {} as Filters,
  result: null as RecommendResponse | null,
  votes: {} as Record<string, 1 | -1>,
  // live pipeline diagram of the last run
  flow: {
    nodes: [] as PipelineNode[],
    states: {} as Record<string, NodeState>,
    status: 'idle' as 'idle' | 'running' | 'done' | 'error',
    modelVersion: '',
  },
})

watch(
  () => store.theme,
  (theme) => {
    document.documentElement.dataset.theme = theme
    try {
      localStorage.setItem('theme', theme)
    } catch {
      /* only for this session */
    }
  },
  { immediate: true },
)

export function toggleTheme() {
  store.theme = store.theme === 'dark' ? 'light' : 'dark'
}

let toastTimer: number | undefined
export function toast(text: string, error = false) {
  store.toast = { text, error }
  window.clearTimeout(toastTimer)
  toastTimer = window.setTimeout(() => (store.toast = null), 2200)
}

let metaPromise: Promise<void> | null = null
export function loadMeta(): Promise<void> {
  metaPromise ??= api
    .meta()
    .then((m) => {
      store.meta = m
      store.metaError = ''
    })
    .catch((e: Error) => {
      store.metaError = e.message
      metaPromise = null
    })
  return metaPromise
}
