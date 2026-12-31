// Types mirror api/schemas.py. All calls go to /api (proxied to :8000 in development).

export interface JobSummary {
  job_id: string
  title: string
  company_key: string
  company_name: string
  family: string
  location_raw: string
  country: string
  region: string
  workplace_type: string
  employment_type: string
  salary_min_year: number | null
  salary_max_year: number | null
  salary_currency: string
  posted_at: string | null
  url: string
}

export interface JobDetail extends JobSummary {
  description: string
  department_raw: string
  locations: string[]
  n_postings: number
  source: string
  is_active: boolean
}

export interface JobPage {
  total: number
  page: number
  page_size: number
  items: JobSummary[]
}

export interface ScoredJob {
  job: JobSummary
  score: number
  matched_skills: string[]
  reason: string
}

export interface RecommendResponse {
  request_id: string
  model_name: string
  model_version: string
  predicted_family: string | null
  cv_skills: string[]
  filters: Record<string, string | number>
  warnings: string[]
  items: ScoredJob[]
}

export interface Count {
  key: string
  count: number
}

export interface Stats {
  total_jobs: number
  total_companies: number
  remote_share: number
  with_salary: number
  by_family: Count[]
  by_country: Count[]
  by_workplace: Count[]
  by_employment: Count[]
  top_companies: Count[]
  by_month: Count[]
  salary_usd: Count[]
  median_salary_usd: number | null
  new_last_30d: number
  family_workplace: Cell[]
  country_family: Cell[]
  salary_by_family: SalaryRange[]
}

export interface Cell {
  row: string
  col: string
  count: number
}

export interface SalaryRange {
  key: string
  p25: number
  median: number
  p75: number
  n: number
}

export interface PipelineNode {
  id: string
  label: string
  group: string // 'web' | 'model' on the recommend page; 'input' | 'pipeline' | 'output' for postings
  hint?: string // what the step does
}

export type StepStatus = 'pending' | 'running' | 'done' | 'error'

export interface NodeState {
  status: StepStatus
  ms?: number
  detail?: string // short result, on the card
  facts?: [string, string][] // full result, on hover
  input?: [string, string][] // what the step read, in its popup
  output?: [string, string][] // what the step produced, in its popup
  how?: string[] // what the step did, with the real numbers, in its popup
  text?: { label: string; body: string } // a piece of text, in its popup
  tables?: { label: string; head: string[]; rows: string[][] }[] // small tables, in its popup
}

export interface StepEvent extends Omit<NodeState, 'status'> {
  id: string
  status: Exclude<StepStatus, 'pending'>
}

export type StreamEvent =
  | { event: 'plan'; data: { nodes: PipelineNode[]; model_version: string } }
  | { event: 'step'; data: StepEvent }
  | { event: 'result'; data: RecommendResponse }
  | { event: 'error'; data: { message: string } }

export interface Meta {
  families: string[]
  countries: Count[]
  workplace_types: string[]
  employment_types: string[]
  model_name: string
  model_version: string
  total_jobs: number
  demo_data: boolean
  pipeline: PipelineNode[]
}

export interface Filters {
  family?: string
  country?: string
  workplace_type?: string
  employment_type?: string
  min_salary?: number | null
}

// ── Employer postings (api/ingest.py) ──
export interface JobPost {
  company_name: string
  title: string
  description: string
  location: string
  country: string
  workplace_type: '' | 'remote' | 'hybrid' | 'onsite'
  employment_type: string
  department: string
  salary_min: number | null
  salary_max: number | null
  salary_currency: string
  salary_period: '' | 'year' | 'month' | 'week' | 'day' | 'hour'
  url: string
  external_id: string
}

export type SubmissionStatus = 'published' | 'updated' | 'rejected' | 'duplicate' | 'error' | 'invalid' | 'processing'

export interface Submission {
  id: number | null
  batch_id: string
  created_at: string | null
  company_name: string
  title: string
  status: SubmissionStatus
  message: string
  job_id: string
  steps: (StepEvent & { facts?: [string, string][] })[]
}

export interface BatchResult {
  batch_id: string
  total: number
  counts: Partial<Record<SubmissionStatus, number>>
  items: Submission[]
}

export interface IngestPlan {
  nodes: PipelineNode[]
  lanes: Record<string, string>
  fields: string[]
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message)
  }
}

async function send(path: string, init?: RequestInit): Promise<Response> {
  let res: Response
  try {
    res = await fetch(`/api${path}`, init)
  } catch {
    throw new ApiError(0, 'Cannot reach the server. Is the backend running?')
  }
  if (!res.ok) {
    let message = `Error ${res.status}`
    try {
      const body = await res.json()
      if (typeof body.detail === 'string') message = body.detail
      else if (Array.isArray(body.detail)) message = body.detail.map((d: { msg: string }) => d.msg).join('; ')
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, message)
  }
  return res
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  return (await send(path, init)).json() as Promise<T>
}

function recommendForm(cv: { file?: File | null; text?: string }, filters: Filters, k: number): FormData {
  const form = new FormData()
  if (cv.file) form.append('file', cv.file)
  if (cv.text) form.append('text', cv.text)
  for (const [key, v] of Object.entries(filters)) {
    if (v !== undefined && v !== null && v !== '') form.append(key, String(v))
  }
  form.append('k', String(k))
  return form
}

function query(params: object): string {
  const q = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== '') q.set(k, String(v))
  }
  const s = q.toString()
  return s ? `?${s}` : ''
}

export const api = {
  employerPlan: () => request<IngestPlan>('/employer/plan'),
  postJob: (post: JobPost) =>
    request<Submission>('/employer/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(post) }),
  uploadJobs: (file: File) => {
    const form = new FormData()
    form.append('file', file)
    return request<BatchResult>('/employer/upload', { method: 'POST', body: form })
  },
  submissions: (page = 1, page_size = 10) =>
    request<{ total: number; page: number; page_size: number; items: Submission[] }>(`/employer/submissions${query({ page, page_size })}`),
  meta: () => request<Meta>('/meta'),
  stats: () => request<Stats>('/stats'),
  jobs: (params: Filters & { q?: string; sort?: string; page?: number; page_size?: number }) =>
    request<JobPage>(`/jobs${query(params)}`),
  job: (id: string) => request<JobDetail>(`/jobs/${encodeURIComponent(id)}`),
  similar: (id: string) =>
    request<{ model_version: string; items: ScoredJob[] }>(`/jobs/${encodeURIComponent(id)}/similar`),
  recommend: (cv: { file?: File | null; text?: string }, filters: Filters, k = 20) =>
    request<RecommendResponse>('/recommend', { method: 'POST', body: recommendForm(cv, filters, k) }),
  /** Same as recommend, but calls onEvent for each pipeline step as the server runs it (SSE). */
  recommendStream: async (
    cv: { file?: File | null; text?: string },
    filters: Filters,
    onEvent: (e: StreamEvent) => void,
    k = 20,
  ): Promise<void> => {
    const res = await send('/recommend/stream', { method: 'POST', body: recommendForm(cv, filters, k) })
    const reader = res.body!.pipeThrough(new TextDecoderStream()).getReader()
    let buffer = ''
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += value
      let end: number
      while ((end = buffer.indexOf('\n\n')) >= 0) {
        const block = buffer.slice(0, end)
        buffer = buffer.slice(end + 2)
        let event = ''
        let data = ''
        for (const line of block.split('\n')) {
          if (line.startsWith('event: ')) event = line.slice(7)
          else if (line.startsWith('data: ')) data += line.slice(6)
        }
        if (event && data) onEvent({ event, data: JSON.parse(data) } as StreamEvent)
      }
    }
  },
  feedback: (body: { request_id: string; job_id: string; vote: 1 | -1; model_version: string }) =>
    request<{ ok: boolean }>('/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
}
