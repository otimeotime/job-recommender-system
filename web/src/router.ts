import { createRouter, createWebHistory } from 'vue-router'

const APP = 'JobMatch'

// meta.heading / meta.sub are shown in the top bar of the layout.
export const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', name: 'recommend', component: () => import('./views/RecommendView.vue'),
      meta: { heading: 'Gợi ý từ CV', sub: 'Tải CV lên để nhận danh sách công việc phù hợp' } },
    { path: '/jobs', name: 'jobs', component: () => import('./views/JobsView.vue'),
      meta: { heading: 'Tìm việc', sub: 'Tìm theo tên công việc hoặc công ty, không cần CV' } },
    { path: '/jobs/:id', name: 'job', component: () => import('./views/JobDetailView.vue'), props: true,
      meta: { heading: 'Chi tiết công việc', sub: '' } },
    { path: '/post', name: 'post', component: () => import('./views/PostJobView.vue'),
      meta: { heading: 'Đăng tin', sub: 'Doanh nghiệp đăng tin; mỗi tin đi qua pipeline tiền xử lý trước khi vào hệ thống' } },
    { path: '/stats', name: 'stats', component: () => import('./views/StatsView.vue'),
      meta: { heading: 'Thống kê', sub: 'Tổng quan các tin tuyển dụng trong hệ thống' } },
    { path: '/:rest(.*)*', redirect: '/' },
  ],
})

router.afterEach((to) => {
  document.title = to.meta.heading ? `${to.meta.heading} · ${APP}` : APP
})
