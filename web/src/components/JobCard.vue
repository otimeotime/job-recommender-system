<script setup lang="ts">
import { computed } from 'vue'
import { IconMapPin, IconThumbDown, IconThumbUp, IconClock } from '@tabler/icons-vue'
import type { JobSummary } from '../api'
import { EMPLOYMENT, WORKPLACE, company, location, salary, timeAgo } from '../format'

const props = defineProps<{
  job: JobSummary
  score?: number
  reason?: string
  matchedSkills?: string[]
  vote?: 1 | -1
  showFeedback?: boolean
  compact?: boolean
}>()
const emit = defineEmits<{ vote: [value: 1 | -1] }>()

const pay = computed(() => salary(props.job))
const pct = computed(() => (props.score == null ? null : Math.round(props.score * 100)))
</script>

<template>
  <article class="job" :class="{ compact }">
    <div class="head">
      <div class="body">
        <RouterLink :to="{ name: 'job', params: { id: job.job_id } }" class="title">{{ job.title }}</RouterLink>
        <div class="meta">
          <span class="company">{{ company(job) }}</span>
          <span class="dim"><IconMapPin :size="14" />{{ location(job) }}</span>
          <span v-if="job.posted_at && !compact" class="dim"><IconClock :size="14" />{{ timeAgo(job.posted_at) }}</span>
        </div>
      </div>
      <div v-if="pct != null" class="score" :title="`Điểm phù hợp: ${score}`">
        <b class="mono">{{ pct }}%</b><span>phù hợp</span>
      </div>
    </div>

    <div class="tags">
      <span v-if="job.family" class="tag strong">{{ job.family }}</span>
      <span v-if="job.workplace_type !== 'unknown'" class="tag">{{ WORKPLACE[job.workplace_type] ?? job.workplace_type }}</span>
      <span v-if="job.employment_type !== 'unknown' && !compact" class="tag">{{ EMPLOYMENT[job.employment_type] ?? job.employment_type }}</span>
      <span v-if="pay" class="pay mono">{{ pay }}</span>
    </div>

    <div v-if="reason || matchedSkills?.length" class="why">
      <span v-if="reason" class="reason">{{ reason }}</span>
      <span v-for="s in matchedSkills" :key="s" class="skill">{{ s }}</span>
    </div>

    <div v-if="showFeedback" class="feedback">
      <span class="muted">Gợi ý này có phù hợp không?</span>
      <button class="btn sm" :class="{ on: vote === 1 }" title="Phù hợp" :aria-pressed="vote === 1" @click="emit('vote', 1)">
        <IconThumbUp :size="15" /> Có
      </button>
      <button class="btn sm" :class="{ on: vote === -1 }" title="Không phù hợp" :aria-pressed="vote === -1" @click="emit('vote', -1)">
        <IconThumbDown :size="15" /> Không
      </button>
    </div>
  </article>
</template>

<style scoped>
.job { display: flex; flex-direction: column; gap: 10px; padding: 16px 18px; background: var(--app-surface); border-radius: var(--radius-lg); }
.job:hover { background: color-mix(in srgb, var(--app-surface) 92%, var(--app-text)); }
.job.compact { padding: 12px 14px; gap: 8px; }
.head { display: flex; gap: 16px; align-items: flex-start; }
.body { flex: 1; min-width: 0; }
.title { font-size: 15.5px; font-weight: 600; color: var(--app-heading); text-decoration: none; }
.title:hover { text-decoration: underline; }
.compact .title { font-size: 14px; }
.meta { display: flex; gap: 4px 12px; flex-wrap: wrap; margin-top: 4px; font-size: 13px; }
.company { color: var(--app-text); font-weight: 500; text-transform: capitalize; }
.dim { display: inline-flex; align-items: center; gap: 4px; color: var(--app-text-muted); }
.score { text-align: center; min-width: 64px; padding: 6px 8px; border-radius: var(--radius-md); background: var(--app-surface-2); }
.score b { display: block; font-size: 17px; color: var(--app-heading); }
.score span { font-size: 11px; color: var(--app-text-muted); }
.tags { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
.pay { color: var(--app-success); font-weight: 500; margin-left: 2px; }
.why { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; font-size: 12.5px; }
.reason { color: var(--app-text-secondary); margin-right: 4px; }
.skill { padding: 1px 7px; border-radius: var(--radius-sm); background: var(--app-input-bg); color: var(--app-text-secondary); font-family: var(--font-mono); font-size: 12px; }
.feedback { display: flex; gap: 6px; align-items: center; padding-top: 10px; font-size: 12.5px; border-top: 1px solid var(--app-surface-2); }
.feedback .muted { margin-right: auto; }
</style>
