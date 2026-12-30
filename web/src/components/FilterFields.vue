<script setup lang="ts">
// The filter fields used on the recommendation and search pages.
import type { Filters } from '../api'
import { EMPLOYMENT, WORKPLACE, countryName } from '../format'
import { store } from '../store'

const filters = defineModel<Filters>({ required: true })
defineProps<{ vertical?: boolean }>()

// An empty <select> option gives "" back; keep the filter unset instead.
function set<K extends keyof Filters>(key: K, value: string) {
  filters.value[key] = (value || undefined) as Filters[K]
}
function setSalary(value: string) {
  const n = Number(value)
  filters.value.min_salary = value && n > 0 ? n : null
}
</script>

<template>
  <div class="filters" :class="{ vertical }">
    <label class="field-label">Field
      <select class="select" :value="filters.family ?? ''" @change="set('family', ($event.target as HTMLSelectElement).value)">
        <option value="">All</option>
        <option v-for="f in store.meta?.families ?? []" :key="f" :value="f">{{ f }}</option>
      </select>
    </label>
    <label class="field-label">Country
      <select class="select" :value="filters.country ?? ''" @change="set('country', ($event.target as HTMLSelectElement).value)">
        <option value="">All</option>
        <option v-for="c in store.meta?.countries ?? []" :key="c.key" :value="c.key">
          {{ countryName(c.key) }} ({{ c.count.toLocaleString('en-US') }})
        </option>
      </select>
    </label>
    <label class="field-label">Workplace
      <select class="select" :value="filters.workplace_type ?? ''" @change="set('workplace_type', ($event.target as HTMLSelectElement).value)">
        <option value="">All</option>
        <option v-for="w in store.meta?.workplace_types ?? []" :key="w" :value="w">{{ WORKPLACE[w] ?? w }}</option>
      </select>
    </label>
    <label class="field-label">Employment type
      <select class="select" :value="filters.employment_type ?? ''" @change="set('employment_type', ($event.target as HTMLSelectElement).value)">
        <option value="">All</option>
        <option v-for="e in store.meta?.employment_types ?? []" :key="e" :value="e">{{ EMPLOYMENT[e] ?? e }}</option>
      </select>
    </label>
    <label class="field-label"><span>Minimum salary <small>/ yr</small></span>
      <input
        class="input"
        type="number"
        min="0"
        step="10000"
        placeholder="e.g. 80000"
        :value="filters.min_salary ?? ''"
        @change="setSalary(($event.target as HTMLInputElement).value)"
      />
    </label>
  </div>
</template>

<style scoped>
.filters { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 12px; }
.filters.vertical { grid-template-columns: 1fr; gap: 10px; }
</style>
