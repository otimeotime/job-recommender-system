<script setup lang="ts">
// Layout follows the DefaultLayout of the "Intake" (Tiep nhan thong tin) project: a rail sidebar (54px, 212px expanded),
// a 48px top bar with page title · centred search box · tools on the right; content scrolls inside.
import { onMounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import {
  IconChartBar, IconMenu2, IconMoon, IconSearch, IconSparkles, IconSun, IconBriefcase, IconSquarePlus,
} from '@tabler/icons-vue'
import { loadMeta, store, toggleTheme } from './store'

const NAV = [
  { to: '/', label: 'Match from CV', icon: IconSparkles, exact: true },
  { to: '/jobs', label: 'Find jobs', icon: IconBriefcase },
  { to: '/post', label: 'Post a job', icon: IconSquarePlus },
  { to: '/stats', label: 'Stats', icon: IconChartBar },
]

const route = useRoute()
const router = useRouter()
const q = ref('')
watch(() => route.query.q, (v) => (q.value = typeof v === 'string' ? v : ''), { immediate: true })

function search() {
  router.push({ name: 'jobs', query: q.value.trim() ? { q: q.value.trim() } : {} })
}

function isActive(item: (typeof NAV)[number]) {
  return item.exact ? route.path === item.to : route.path.startsWith(item.to)
}

onMounted(loadMeta)
</script>

<template>
  <div class="layout">
    <div class="sidebar-slot" :class="{ expanded: store.sidebarOpen }">
      <aside class="sidebar" :class="{ expanded: store.sidebarOpen }" aria-label="Main menu">
        <header class="sidebar-header">
          <RouterLink to="/" class="brand"><span class="mark">J</span>JobMatch</RouterLink>
          <button class="icon-btn collapse-btn" title="Collapse menu" aria-label="Collapse menu" @click="store.sidebarOpen = false">
            <IconMenu2 :size="20" />
          </button>
          <button class="brand-mini" title="Open menu" aria-label="Open menu" @click="store.sidebarOpen = true">
            <span class="mark">J</span>
          </button>
        </header>

        <nav class="nav">
          <RouterLink
            v-for="item in NAV"
            :key="item.to"
            :to="item.to"
            class="nav-item"
            :class="{ active: isActive(item) }"
            :title="store.sidebarOpen ? undefined : item.label"
          >
            <component :is="item.icon" :size="19" :stroke-width="1.8" />
            <span class="nav-label fade-text">{{ item.label }}</span>
          </RouterLink>
        </nav>

        <footer v-if="store.meta" class="sidebar-footer">
          <div class="model" :title="`Model: ${store.meta.model_version}`">
            <span class="dot" :class="store.meta.model_name === 'mock' ? 'warn' : 'ok'" />
            <span class="fade-text model-text">
              <span class="model-name mono">{{ store.meta.model_version }}</span>
              <span class="muted">{{ store.meta.total_jobs.toLocaleString('en-US') }} job postings</span>
            </span>
          </div>
        </footer>
      </aside>
    </div>

    <div class="main">
      <header class="app-header">
        <div class="header-title">
          <h1 class="page-heading">{{ route.meta.heading }}</h1>
          <span v-if="route.meta.sub" class="page-crumb">{{ route.meta.sub }}</span>
        </div>
        <form class="header-search" role="search" @submit.prevent="search">
          <IconSearch :size="16" class="search-icon" />
          <input v-model="q" class="search-input" placeholder="Search jobs, companies…" aria-label="Search jobs" />
        </form>
        <div class="header-actions">
          <span v-if="store.meta?.demo_data" class="tag warn" title="Companies and job postings are fake; the model is simulated">
            Demo data
          </span>
          <button
            class="icon-btn"
            :title="store.theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'"
            @click="toggleTheme"
          >
            <IconSun v-if="store.theme === 'dark'" :size="18" />
            <IconMoon v-else :size="18" />
          </button>
        </div>
      </header>

      <main class="content">
        <div v-if="store.metaError" class="notice error api-error">{{ store.metaError }}</div>
        <RouterView />
      </main>
    </div>

    <div v-if="store.toast" class="toast" :class="{ error: store.toast.error }" role="status">{{ store.toast.text }}</div>
  </div>
</template>

<style scoped>
.layout { width: 100%; height: 100%; display: flex; overflow: hidden; }

/* ── Sidebar ── */
.sidebar-slot { position: relative; z-index: 200; width: 54px; flex-shrink: 0; transition: width 0.22s cubic-bezier(0.4, 0, 0.2, 1); }
.sidebar-slot.expanded { width: 212px; }
.sidebar {
  position: absolute; inset: 0; display: flex; flex-direction: column;
  background: var(--app-chrome); overflow: hidden;
}
.sidebar-header { display: flex; align-items: center; justify-content: space-between; gap: 8px; height: 48px; padding: 0 8px 0 14px; }
.sidebar:not(.expanded) .sidebar-header { justify-content: center; padding: 0; }
.brand {
  flex: 1; display: flex; align-items: center; gap: 9px; min-width: 0; white-space: nowrap;
  color: var(--app-heading); text-decoration: none; font-weight: 700; font-size: 15px;
}
.mark {
  width: 28px; height: 28px; flex-shrink: 0; display: grid; place-items: center; border-radius: var(--radius-md);
  background: var(--app-primary); color: var(--app-on-primary); font-weight: 700; font-size: 15px;
}
.brand-mini { display: none; padding: 4px; border: none; border-radius: var(--radius-md); background: transparent; cursor: pointer; }
.brand-mini:hover { background: var(--app-surface-hover); }
.sidebar:not(.expanded) .brand,
.sidebar:not(.expanded) .collapse-btn { display: none; }
.sidebar:not(.expanded) .brand-mini { display: grid; place-items: center; }
.collapse-btn { width: 38px; height: 38px; }

.nav { display: flex; flex-direction: column; gap: 4px; padding: 10px 7px; }
.nav-item {
  position: relative; display: flex; align-items: center; gap: 10px; padding: 8px 10px;
  border-radius: var(--radius-md); color: var(--app-text-secondary); text-decoration: none; white-space: nowrap;
}
.nav-item:hover { background: var(--app-surface-hover); color: var(--app-text); }
.nav-item.active { background: var(--app-primary-soft); color: var(--app-primary-text); }
.nav-item.active::before {
  content: ''; position: absolute; left: -7px; top: 8px; bottom: 8px; width: 3px;
  border-radius: 0 3px 3px 0; background: var(--app-primary);
}
.nav-label { font-size: 13.5px; font-weight: 600; }
.sidebar:not(.expanded) .fade-text { display: none; }
.sidebar:not(.expanded) .nav-item { justify-content: center; padding: 9px; }

.sidebar-footer { margin-top: auto; padding: 10px 7px 12px; }
.model { display: flex; align-items: center; gap: 10px; padding: 6px 10px; }
.sidebar:not(.expanded) .model { justify-content: center; padding: 6px 0; }
.dot { width: 8px; height: 8px; flex-shrink: 0; border-radius: var(--radius-pill); }
.dot.ok { background: var(--app-success); }
.dot.warn { background: var(--app-warning); }
.model-text { display: flex; flex-direction: column; min-width: 0; font-size: 11.5px; white-space: nowrap; }
.model-name { font-size: 12px; color: var(--app-text); }

/* ── Top bar: 3 columns, search box always centred ── */
.main { flex: 1; min-width: 0; height: 100%; display: flex; flex-direction: column; }
.app-header {
  height: 48px; flex-shrink: 0; display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(220px, 360px) minmax(0, 1fr);
  align-items: center; gap: 16px; padding: 0 24px; background: var(--app-chrome);
}
.header-title { display: flex; align-items: baseline; gap: 10px; min-width: 0; }
.page-heading {
  flex-shrink: 0; font-size: 15px; font-weight: 700; color: var(--app-heading);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.page-crumb { min-width: 0; font-size: 12px; color: var(--app-text-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.header-search { position: relative; min-width: 0; }
.search-icon { position: absolute; left: 10px; top: 50%; transform: translateY(-50%); color: var(--app-text-muted); pointer-events: none; }
.search-input {
  width: 100%; padding: 7px 12px 7px 32px; border: none; border-radius: var(--radius-md);
  background: var(--app-input-bg); color: var(--app-text); font-family: inherit; font-size: 13.5px;
}
.search-input::placeholder { color: var(--app-text-muted); }
.header-actions { justify-self: end; display: flex; align-items: center; gap: 8px; }

.content { position: relative; flex: 1; min-height: 0; overflow: hidden; display: flex; flex-direction: column; }
.content > :deep(.page) { flex: 1; min-height: 0; }
.api-error { margin: 12px 24px 0; }

@media (max-width: 768px) {
  .app-header { grid-template-columns: minmax(0, 1fr) auto; padding: 0 12px; }
  .header-search, .page-crumb { display: none; }
  .sidebar-slot.expanded { width: 54px; }
  .sidebar.expanded { width: 212px; right: auto; box-shadow: var(--app-shadow-lg); }
}
</style>
