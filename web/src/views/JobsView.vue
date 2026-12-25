<script setup lang="ts">
import { onMounted, reactive, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { IconAlertTriangle, IconSearch } from '@tabler/icons-vue'
import { api, type Filters, type JobPage } from '../api'
import FilterFields from '../components/FilterFields.vue'
import JobCard from '../components/JobCard.vue'
import Pager from '../components/Pager.vue'

const route = useRoute()
const router = useRouter()

// Search state lives in the URL, so a search can be shared and survives going back.
const str = (v: unknown) => (typeof v === 'string' && v ? v : undefined)
const q = ref(str(route.query.q) ?? '')
const sort = ref(str(route.query.sort) ?? 'newest')
const page = ref(Number(route.query.page) || 1)
const filters = reactive<Filters>({
  family: str(route.query.family),
  country: str(route.query.country),
  workplace_type: str(route.query.workplace_type),
  employment_type: str(route.query.employment_type),
  min_salary: Number(route.query.min_salary) || null,
})

const data = ref<JobPage | null>(null)
const loading = ref(false)
const error = ref('')
const PAGE_SIZE = 20

async function load() {
  loading.value = true
  error.value = ''
  const params = { ...filters, q: q.value.trim(), sort: sort.value, page: page.value }
  const inUrl = Object.entries(params).filter(([k, v]) => v !== undefined && v !== null && v !== '' && !(k === 'page' && v === 1))
  router.replace({ query: Object.fromEntries(inUrl.map(([k, v]) => [k, String(v)])) })
  try {
    data.value = await api.jobs({ ...params, page_size: PAGE_SIZE })
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    loading.value = false
  }
}

function search() {
  if (page.value === 1) load()
  else page.value = 1 // the page watcher loads
}

// The search box in the top bar navigates here with ?q=
watch(() => route.query.q, (v) => {
  const next = str(v) ?? ''
  if (next !== q.value) {
    q.value = next
    search()
  }
})
watch([filters, sort], search, { deep: true })
watch(page, load)
onMounted(load)
</script>

<template>
  <div class="page">
    <div class="page-inner">
      <section class="card bar">
        <form class="search-row" @submit.prevent="search">
          <div class="search-box">
            <IconSearch :size="18" class="icon" />
            <input v-model="q" class="input lg" placeholder="Ví dụ: data engineer, product designer, nurse…" aria-label="Từ khoá" />
          </div>
          <button class="btn primary lg" type="submit">Tìm</button>
        </form>
        <FilterFields v-model="filters" />
      </section>

      <div class="list-head">
        <span class="muted">
          <template v-if="data"><b class="mono total">{{ data.total.toLocaleString('vi-VN') }}</b> công việc</template>
        </span>
        <label class="sort muted small">Sắp xếp
          <select v-model="sort" class="select">
            <option value="newest">Mới nhất</option>
            <option value="salary">Lương cao nhất</option>
            <option value="title">Theo tên A–Z</option>
          </select>
        </label>
      </div>

      <div v-if="error" class="notice error"><IconAlertTriangle :size="18" />{{ error }}</div>
      <div v-else class="list" :class="{ loading }">
        <div v-if="!data && loading" class="card skeleton"><i v-for="n in 8" :key="n" /></div>
        <JobCard v-for="job in data?.items ?? []" :key="job.job_id" :job="job" />
        <div v-if="data && !data.items.length" class="state">Không có kết quả. Thử từ khoá khác hoặc bỏ bớt bộ lọc.</div>
      </div>

      <Pager v-if="data" v-model="page" :total="data.total" :page-size="PAGE_SIZE" />
    </div>
  </div>
</template>

<style scoped>
.bar { gap: 14px; }
.search-row { display: flex; gap: 8px; }
.search-box { position: relative; flex: 1; }
.search-box .icon { position: absolute; left: 12px; top: 50%; transform: translateY(-50%); color: var(--app-text-muted); pointer-events: none; }
.search-box .input { padding-left: 38px; }
.list-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
.total { color: var(--app-heading); font-size: 14px; }
.sort { display: flex; align-items: center; gap: 8px; }
.sort .select { width: 170px; }
.list { display: flex; flex-direction: column; gap: 8px; transition: opacity 0.15s; }
.list.loading { opacity: 0.55; }
</style>
