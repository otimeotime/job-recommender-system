// Display labels and number formatting shared by the pages.
import type { JobSummary } from './api'

export const WORKPLACE: Record<string, string> = {
  remote: 'Remote',
  hybrid: 'Hybrid',
  onsite: 'Tại văn phòng',
  unknown: 'Chưa rõ',
}

export const EMPLOYMENT: Record<string, string> = {
  full_time: 'Toàn thời gian',
  part_time: 'Bán thời gian',
  full_or_part_time: 'Toàn/bán thời gian',
  contract: 'Hợp đồng',
  internship: 'Thực tập',
  temporary: 'Thời vụ',
  unknown: 'Chưa rõ',
}

const countryNames = new Intl.DisplayNames(['vi'], { type: 'region' })

export function countryName(code: string): string {
  if (!code) return 'Không rõ'
  try {
    return countryNames.of(code) ?? code
  } catch {
    return code
  }
}

function money(n: number, currency: string): string {
  try {
    return new Intl.NumberFormat('en-US', {
      style: 'currency',
      currency: currency || 'USD',
      notation: 'compact',
      maximumFractionDigits: 1,
    }).format(n)
  } catch {
    return `${Math.round(n / 1000)}k ${currency}`
  }
}

export function salary(job: Pick<JobSummary, 'salary_min_year' | 'salary_max_year' | 'salary_currency'>): string {
  const { salary_min_year: lo, salary_max_year: hi, salary_currency: cur } = job
  if (hi == null && lo == null) return ''
  if (lo != null && hi != null && lo !== hi) return `${money(lo, cur)} – ${money(hi, cur)} / năm`
  return `${money((hi ?? lo) as number, cur)} / năm`
}

export function timeAgo(iso: string | null): string {
  if (!iso) return ''
  const days = Math.floor((Date.now() - new Date(iso).getTime()) / 86_400_000)
  if (days < 1) return 'Hôm nay'
  if (days < 30) return `${days} ngày trước`
  if (days < 365) return `${Math.floor(days / 30)} tháng trước`
  return `${Math.floor(days / 365)} năm trước`
}

export function company(job: Pick<JobSummary, 'company_name' | 'company_key'>): string {
  return job.company_name || job.company_key.replace(/^demo-/, '').replace(/-/g, ' ')
}

export function location(job: Pick<JobSummary, 'location_raw' | 'country'>): string {
  return job.location_raw || countryName(job.country)
}
