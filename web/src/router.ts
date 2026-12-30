import { createRouter, createWebHistory } from 'vue-router'

const APP = 'JobMatch'

// meta.heading / meta.sub are shown in the top bar of the layout.
export const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', name: 'recommend', component: () => import('./views/RecommendView.vue'),
      meta: { heading: 'Match from CV', sub: 'Upload your CV to get a list of matching jobs' } },
    { path: '/jobs', name: 'jobs', component: () => import('./views/JobsView.vue'),
      meta: { heading: 'Find jobs', sub: 'Search by job title or company, no CV needed' } },
    { path: '/jobs/:id', name: 'job', component: () => import('./views/JobDetailView.vue'), props: true,
      meta: { heading: 'Job details', sub: '' } },
    { path: '/post', name: 'post', component: () => import('./views/PostJobView.vue'),
      meta: { heading: 'Post a job', sub: 'Employers post jobs; each posting goes through the preprocessing pipeline before entering the system' } },
    { path: '/stats', name: 'stats', component: () => import('./views/StatsView.vue'),
      meta: { heading: 'Stats', sub: 'Overview of the job postings in the system' } },
    { path: '/:rest(.*)*', redirect: '/' },
  ],
})

router.afterEach((to) => {
  document.title = to.meta.heading ? `${to.meta.heading} · ${APP}` : APP
})
