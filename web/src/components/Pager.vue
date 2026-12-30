<script setup lang="ts">
import { computed } from 'vue'
import { IconChevronLeft, IconChevronRight } from '@tabler/icons-vue'

const page = defineModel<number>({ required: true })
const props = defineProps<{ total: number; pageSize: number }>()

const pages = computed(() => Math.max(1, Math.ceil(props.total / props.pageSize)))
// Current page with two neighbours, plus first and last; null marks a gap.
const items = computed(() => {
  const n = pages.value, p = page.value
  const keep = new Set([1, n, p - 2, p - 1, p, p + 1, p + 2].filter((i) => i >= 1 && i <= n))
  const sorted = [...keep].sort((a, b) => a - b)
  const out: (number | null)[] = []
  sorted.forEach((i, idx) => {
    if (idx && i - sorted[idx - 1] > 1) out.push(null)
    out.push(i)
  })
  return out
})
</script>

<template>
  <nav v-if="pages > 1" class="pager" aria-label="Pagination">
    <button class="btn sm ghost" :disabled="page <= 1" aria-label="Previous page" @click="page--"><IconChevronLeft :size="16" /></button>
    <template v-for="(i, idx) in items" :key="idx">
      <span v-if="i === null" class="gap">…</span>
      <button v-else class="btn sm mono" :class="i === page ? 'primary' : 'ghost'" :aria-current="i === page ? 'page' : undefined" @click="page = i">
        {{ i }}
      </button>
    </template>
    <button class="btn sm ghost" :disabled="page >= pages" aria-label="Trang sau" @click="page++"><IconChevronRight :size="16" /></button>
  </nav>
</template>

<style scoped>
.pager { display: flex; justify-content: center; align-items: center; gap: 4px; padding-top: 8px; }
.pager .btn { min-width: 32px; }
.gap { color: var(--app-text-muted); padding: 0 4px; }
</style>
