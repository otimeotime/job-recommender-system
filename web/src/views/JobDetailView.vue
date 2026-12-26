<script setup lang="ts">
import { ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { IconAlertTriangle, IconArrowLeft, IconExternalLink } from '@tabler/icons-vue'
import { api, type JobDetail, type ScoredJob } from '../api'
import JobCard from '../components/JobCard.vue'
import { EMPLOYMENT, WORKPLACE, company, countryName, salary, timeAgo } from '../format'

const props = defineProps<{ id: string }>()
const router = useRouter()

const job = ref<JobDetail | null>(null)
const similar = ref<ScoredJob[]>([])
const error = ref('')
const loading = ref(false)

async function load(id: string) {
  loading.value = true
  error.value = ''
  similar.value = []
  try {
    job.value = await api.job(id)
    document.title = `${job.value.title} · JobMatch`
    api.similar(id).then((r) => (similar.value = r.items)).catch(() => (similar.value = []))
  } catch (e) {
    job.value = null
    error.value = (e as Error).message
  } finally {
    loading.value = false
  }
}

watch(() => props.id, load, { immediate: true })

function back() {
  if (window.history.state?.back) router.back()
  else router.push('/jobs')
}
</script>

<template>
  <div class="page">
    <div class="page-inner">
      <div><button class="btn ghost sm" @click="back"><IconArrowLeft :size="16" /> Quay lại</button></div>

      <div v-if="error" class="notice error"><IconAlertTriangle :size="18" />{{ error }}</div>
      <div v-else-if="loading && !job" class="card skeleton"><i v-for="n in 10" :key="n" /></div>

      <div v-else-if="job" class="layout">
        <article class="card main">
          <span v-if="!job.is_active" class="tag bad closed">Tin đã đóng</span>
          <h1 class="title">{{ job.title }}</h1>
          <div class="company">{{ company(job) }}</div>
          <div class="tags">
            <span v-if="job.family" class="tag strong">{{ job.family }}</span>
            <span v-if="job.workplace_type !== 'unknown'" class="tag">{{ WORKPLACE[job.workplace_type] }}</span>
            <span v-if="job.employment_type !== 'unknown'" class="tag">{{ EMPLOYMENT[job.employment_type] }}</span>
          </div>
          <div class="description">{{ job.description }}</div>
        </article>

        <aside class="side">
          <div class="card facts">
            <a v-if="job.url" class="btn primary lg block" :href="job.url" target="_blank" rel="noopener">
              Xem tin gốc &amp; ứng tuyển <IconExternalLink :size="16" />
            </a>
            <dl>
              <template v-if="salary(job)"><dt>Lương</dt><dd class="pay mono">{{ salary(job) }}</dd></template>
              <dt>Địa điểm</dt>
              <dd>
                <div v-for="l in job.locations.length ? job.locations.slice(0, 8) : [job.location_raw]" :key="l">{{ l || countryName(job.country) }}</div>
                <div v-if="job.locations.length > 8" class="muted">và {{ job.locations.length - 8 }} nơi khác</div>
              </dd>
              <template v-if="job.department_raw"><dt>Bộ phận</dt><dd>{{ job.department_raw }}</dd></template>
              <template v-if="job.posted_at">
                <dt>Đăng</dt><dd>{{ timeAgo(job.posted_at) }} <span class="muted mono">{{ new Date(job.posted_at).toLocaleDateString('vi-VN') }}</span></dd>
              </template>
              <template v-if="job.n_postings > 1"><dt>Số tin gộp</dt><dd>{{ job.n_postings }} tin giống nhau</dd></template>
              <dt>Nguồn</dt><dd class="cap">{{ job.source }}</dd>
              <dt>Mã</dt><dd class="mono muted">{{ job.job_id }}</dd>
            </dl>
          </div>

          <div v-if="similar.length" class="similar">
            <h2 class="similar-title">Công việc tương tự</h2>
            <JobCard v-for="s in similar" :key="s.job.job_id" :job="s.job" :matched-skills="s.matched_skills.slice(0, 4)" compact />
          </div>
        </aside>
      </div>
    </div>
  </div>
</template>

<style scoped>
.layout { display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: 16px; align-items: start; }
.main { gap: 0; padding: 24px 28px; }
.closed { align-self: flex-start; margin-bottom: 10px; }
.title { font-size: 22px; font-weight: 700; color: var(--app-heading); }
.company { color: var(--app-text-secondary); font-size: 15px; margin-top: 6px; text-transform: capitalize; }
.tags { display: flex; gap: 6px; flex-wrap: wrap; margin: 14px 0 20px; }
.description {
  white-space: pre-line; line-height: 1.7; font-size: 14.5px; color: var(--app-text-secondary);
  padding-top: 18px; border-top: 1px solid var(--app-surface-2); overflow-wrap: anywhere;
}
.side { display: flex; flex-direction: column; gap: 16px; position: sticky; top: 0; }
dl { margin: 0; display: grid; grid-template-columns: 84px 1fr; gap: 10px 8px; font-size: 13.5px; }
dt { color: var(--app-text-muted); }
dd { margin: 0; min-width: 0; overflow-wrap: anywhere; }
.pay { color: var(--app-success); font-size: 13px; }
.cap { text-transform: capitalize; }
.similar { display: flex; flex-direction: column; gap: 8px; }
.similar-title { font-size: 14px; font-weight: 600; color: var(--app-heading); }
@media (max-width: 900px) {
  .layout { grid-template-columns: 1fr; }
  .side { position: static; }
}
</style>
