<script setup lang="ts">
// Employers post jobs here (one by form, or many from a CSV/JSON file). Each posting runs the
// team's preprocessing (J1–J7) on the server; the page shows whether it was published and why not.
import { computed, onMounted, reactive, ref } from 'vue'
import { RouterLink } from 'vue-router'
import { IconDownload, IconFileText, IconUpload } from '@tabler/icons-vue'
import { api, type BatchResult, type IngestPlan, type JobPost, type Submission, type SubmissionStatus } from '../api'
import Pager from '../components/Pager.vue'
import { EMPLOYMENT, WORKPLACE } from '../format'
import { toast } from '../store'

const STATUS: Record<SubmissionStatus, { text: string; tone: string }> = {
  published: { text: 'Đã đăng', tone: 'ok' },
  updated: { text: 'Đã cập nhật', tone: 'ok' },
  duplicate: { text: 'Trùng tin', tone: 'warn' },
  rejected: { text: 'Bị loại', tone: 'bad' },
  invalid: { text: 'Sai dữ liệu', tone: 'bad' },
  error: { text: 'Lỗi', tone: 'bad' },
  processing: { text: 'Đang xử lý', tone: '' },
}
const EMPTY: JobPost = {
  company_name: '', title: '', description: '', location: '', country: '', workplace_type: '', employment_type: '',
  department: '', salary_min: null, salary_max: null, salary_currency: 'USD', salary_period: 'year', url: '', external_id: '',
}
const EXAMPLE: JobPost = {
  company_name: 'Example Analytics', title: 'Senior Data Analyst', location: 'Austin, TX', country: 'US',
  workplace_type: 'hybrid', employment_type: 'Full-time', department: 'Analytics', salary_min: 95000, salary_max: 125000,
  salary_currency: 'USD', salary_period: 'year', url: '', external_id: 'DA-2026-01',
  description:
    'We are looking for a Senior Data Analyst to join our analytics team. You will build dashboards in Tableau, ' +
    'write SQL and Python to analyse product data, and work with product managers to design A/B tests. ' +
    'Requirements: 4+ years of experience with SQL and Python, statistics, and clear communication with non-technical stakeholders.',
}
const EMPLOYMENT_INPUT = ['Full-time', 'Part-time', 'Contract', 'Internship', 'Temporary']
const PERIODS = { year: 'năm', month: 'tháng', week: 'tuần', day: 'ngày', hour: 'giờ' }

const mode = ref<'form' | 'file'>('form')
const form = reactive<JobPost>({ ...EMPTY })
const file = ref<File | null>(null)
const dragging = ref(false)
const fileInput = ref<HTMLInputElement>()
const busy = ref(false)
const error = ref('')

const plan = ref<IngestPlan | null>(null)
const selected = ref<Submission | null>(null)
const batch = ref<BatchResult | null>(null)
const history = ref<{ total: number; items: Submission[] }>({ total: 0, items: [] })
const historyPage = ref(1)
const HISTORY_SIZE = 10

const canSubmit = computed(() =>
  mode.value === 'form' ? !!(form.company_name.trim() && form.title.trim() && form.description.trim()) : !!file.value,
)

onMounted(async () => {
  try {
    plan.value = await api.employerPlan()
    await loadHistory()
  } catch (e) {
    error.value = (e as Error).message
  }
})

async function loadHistory(page = historyPage.value) {
  historyPage.value = page
  const res = await api.submissions(page, HISTORY_SIZE)
  history.value = { total: res.total, items: res.items }
}


async function submit() {
  busy.value = true
  error.value = ''
  batch.value = null
  try {
    if (mode.value === 'form') {
      const result = await api.postJob({ ...form })
      selected.value = result
      toast(`${STATUS[result.status].text}: ${result.title}`, !['published', 'updated'].includes(result.status))
    } else if (file.value) {
      selected.value = null
      batch.value = await api.uploadJobs(file.value)
    }
    await loadHistory(1)
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}

function pick(f: File | undefined | null) {
  if (!f) return
  if (!/\.(csv|json)$/i.test(f.name)) return toast('Chỉ nhận file CSV hoặc JSON', true)
  file.value = f
}

function onDrop(e: DragEvent) {
  dragging.value = false
  pick(e.dataTransfer?.files[0])
}

const fmtTime = (iso: string | null) => (iso ? new Date(iso).toLocaleString('vi-VN', { dateStyle: 'short', timeStyle: 'short' }) : '')
const countText = (b: BatchResult) =>
  Object.entries(b.counts).map(([k, n]) => `${n} ${STATUS[k as SubmissionStatus]?.text.toLowerCase() ?? k}`).join(' · ')
</script>

<template>
  <div class="page">
    <div class="page-inner layout">
      <!-- Left: the posting -->
      <section class="card input-card">
        <div class="segmented block" role="tablist">
          <button :class="{ active: mode === 'form' }" role="tab" @click="mode = 'form'">Nhập form</button>
          <button :class="{ active: mode === 'file' }" role="tab" @click="mode = 'file'">Tải file</button>
        </div>

        <template v-if="mode === 'form'">
          <div class="row-between">
            <h2>Thông tin tin tuyển dụng</h2>
            <button class="btn ghost sm" type="button" @click="Object.assign(form, EXAMPLE)">Điền ví dụ</button>
          </div>
          <label class="field-label"><span>Công ty <b class="req">*</b></span>
            <input v-model="form.company_name" class="input" maxlength="200" placeholder="Tên công ty" />
          </label>
          <label class="field-label"><span>Tiêu đề <b class="req">*</b></span>
            <input v-model="form.title" class="input" maxlength="300" placeholder="Ví dụ: Data Engineer" />
          </label>
          <label class="field-label"><span>Mô tả công việc <b class="req">*</b> <small>(tiếng Anh, từ 200 ký tự)</small></span>
            <textarea v-model="form.description" class="textarea" rows="8" maxlength="60000" placeholder="Nhiệm vụ, yêu cầu, quyền lợi…" />
            <small class="counter mono">{{ form.description.length.toLocaleString('vi-VN') }} ký tự</small>
          </label>
          <div class="two">
            <label class="field-label"><span>Địa điểm</span>
              <input v-model="form.location" class="input" placeholder="Austin, TX" />
            </label>
            <label class="field-label"><span>Quốc gia</span>
              <input v-model="form.country" class="input" placeholder="US hoặc United States" />
            </label>
          </div>
          <div class="two">
            <label class="field-label"><span>Hình thức</span>
              <select v-model="form.workplace_type" class="select">
                <option value="">Không nêu</option>
                <option v-for="k in ['remote', 'hybrid', 'onsite']" :key="k" :value="k">{{ WORKPLACE[k] }}</option>
              </select>
            </label>
            <label class="field-label"><span>Loại hợp đồng</span>
              <select v-model="form.employment_type" class="select">
                <option value="">Không nêu</option>
                <option v-for="k in EMPLOYMENT_INPUT" :key="k" :value="k">{{ k }}</option>
              </select>
            </label>
          </div>
          <label class="field-label"><span>Lương <small>(không bắt buộc)</small></span>
            <div class="salary">
              <input v-model.number="form.salary_min" class="input" type="number" min="0" placeholder="Từ" />
              <input v-model.number="form.salary_max" class="input" type="number" min="0" placeholder="Đến" />
              <input v-model="form.salary_currency" class="input cur" maxlength="8" />
              <select v-model="form.salary_period" class="select">
                <option v-for="(t, k) in PERIODS" :key="k" :value="k">/ {{ t }}</option>
              </select>
            </div>
          </label>
          <div class="two">
            <label class="field-label"><span>Phòng ban</span>
              <input v-model="form.department" class="input" placeholder="Analytics" />
            </label>
            <label class="field-label"><span>Mã tin <small>(gửi lại để sửa)</small></span>
              <input v-model="form.external_id" class="input" placeholder="DA-2026-01" />
            </label>
          </div>
          <label class="field-label"><span>Link ứng tuyển</span>
            <input v-model="form.url" class="input" placeholder="https://…" />
          </label>
        </template>

        <template v-else>
          <div
            class="drop"
            :class="{ dragging, picked: file }"
            role="button"
            tabindex="0"
            @click="fileInput?.click()"
            @keydown.enter.space.prevent="fileInput?.click()"
            @dragover.prevent="dragging = true"
            @dragleave="dragging = false"
            @drop.prevent="onDrop"
          >
            <input ref="fileInput" type="file" accept=".csv,.json" hidden @change="pick(($event.target as HTMLInputElement).files?.[0])" />
            <template v-if="file">
              <IconFileText :size="30" :stroke-width="1.5" />
              <b class="file-name">{{ file.name }}</b>
              <span class="muted small">{{ (file.size / 1024).toFixed(0) }} KB · bấm hoặc kéo file khác để đổi</span>
            </template>
            <template v-else>
              <IconUpload :size="30" :stroke-width="1.5" />
              <span>Kéo thả file vào đây hoặc <u>chọn file</u></span>
              <span class="muted small">CSV hoặc JSON, tối đa 500 tin</span>
            </template>
          </div>
          <a class="btn ghost sm template" href="/api/employer/template.csv" download><IconDownload :size="15" /> Tải file CSV mẫu</a>
          <p class="muted small cols">
            Cột: <span v-for="f in plan?.fields ?? []" :key="f" class="mono">{{ f }}</span>
          </p>
        </template>

        <button class="btn primary lg block" :disabled="!canSubmit || busy" @click="submit">
          {{ busy ? 'Đang xử lý…' : mode === 'form' ? 'Đăng tin' : 'Tải lên và xử lý' }}
        </button>
      </section>

      <!-- Right: what the pipeline did, and the postings so far -->
      <section class="results">
        <div v-if="error" class="notice error">{{ error }}</div>

        <div v-if="selected" class="outcome" :class="STATUS[selected.status].tone">
          <span class="tag" :class="STATUS[selected.status].tone">{{ STATUS[selected.status].text }}</span>
          <b class="outcome-title">{{ selected.title }}</b>
          <span class="muted">· {{ selected.company_name }}</span>
          <span class="outcome-msg">{{ selected.message }}</span>
          <RouterLink v-if="['published', 'updated'].includes(selected.status)" class="btn ghost sm" :to="`/jobs/${encodeURIComponent(selected.job_id)}`">
            Xem tin
          </RouterLink>
        </div>

        <div v-if="batch" class="card">
          <div class="row-between">
            <h2>Kết quả file · {{ batch.total }} tin</h2>
            <span class="muted small">{{ countText(batch) }}</span>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead><tr><th>#</th><th>Tiêu đề</th><th>Công ty</th><th>Kết quả</th><th>Chi tiết</th></tr></thead>
              <tbody>
                <tr v-for="(s, i) in batch.items" :key="i">
                  <td class="mono muted">{{ i + 1 }}</td>
                  <td>{{ s.title || '—' }}</td>
                  <td>{{ s.company_name || '—' }}</td>
                  <td><span class="tag" :class="STATUS[s.status].tone">{{ STATUS[s.status].text }}</span></td>
                  <td class="muted small">{{ s.message }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <div class="card">
          <div class="row-between">
            <h2>Tin đã gửi gần đây</h2>
            <span class="muted small">{{ history.total.toLocaleString('vi-VN') }} lần gửi</span>
          </div>
          <div v-if="!history.items.length" class="state">Chưa có tin nào. Thử bấm “Điền ví dụ” rồi “Đăng tin”.</div>
          <div v-else class="table-wrap">
            <table class="data-table">
              <thead><tr><th>Thời gian</th><th>Tiêu đề</th><th>Công ty</th><th>Kết quả</th><th>Chi tiết</th></tr></thead>
              <tbody>
                <tr v-for="s in history.items" :key="s.id ?? s.title">
                  <td class="mono muted nowrap">{{ fmtTime(s.created_at) }}</td>
                  <td>{{ s.title }}</td>
                  <td>{{ s.company_name }}</td>
                  <td><span class="tag" :class="STATUS[s.status].tone">{{ STATUS[s.status].text }}</span></td>
                  <td class="muted small">{{ s.message }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <Pager :model-value="historyPage" :total="history.total" :page-size="HISTORY_SIZE" @update:model-value="loadHistory" />
        </div>
      </section>
    </div>
  </div>
</template>

<style scoped>
.layout { display: grid; grid-template-columns: 380px minmax(0, 1fr); gap: 16px; align-items: start; }
/* sticky, so it scrolls on its own when taller than the screen (header 48 + padding 16 + gap 16) */
.input-card { position: sticky; top: 0; max-height: calc(100dvh - 80px); overflow-y: auto; overscroll-behavior: contain; scrollbar-width: thin; }
.input-card h2 { margin: 2px 0 0; }
.row-between { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.req { color: var(--app-danger); font-weight: 600; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.salary { display: grid; grid-template-columns: 1fr 1fr 64px 84px; gap: 6px; }
.counter { align-self: flex-end; color: var(--app-text-muted); font-weight: 400; }
.drop {
  display: flex; flex-direction: column; align-items: center; gap: 6px; padding: 26px 14px; text-align: center;
  border: 1.5px dashed var(--app-border-strong); border-radius: var(--radius-lg); background: var(--app-surface-2);
  color: var(--app-text-secondary); font-size: 14px; cursor: pointer;
}
:root[data-theme='dark'] .drop { border-color: #3a3a3a; }
.drop:hover, .drop.dragging { background: var(--app-surface-hover); color: var(--app-text); }
.drop.picked { border-style: solid; }
.file-name { color: var(--app-text); word-break: break-all; }
.template { align-self: flex-start; }
.cols { margin: 0; line-height: 1.8; }
.cols .mono { margin-right: 6px; padding: 1px 5px; border-radius: 3px; background: var(--app-surface-2); font-size: 11.5px; }

.results { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
.outcome { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; padding: 10px 14px; border-radius: 6px; background: var(--app-surface); }
.outcome-title { color: var(--app-heading); }
.outcome-msg { flex: 1; min-width: 200px; color: var(--app-text-muted); font-size: 13px; }
.table-wrap { overflow: auto; }
.nowrap { white-space: nowrap; }
@media (max-width: 1000px) {
  .layout { grid-template-columns: 1fr; }
  .input-card { position: static; max-height: none; overflow: visible; }
}
</style>
