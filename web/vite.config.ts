import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// In development the API runs on :8000 (uvicorn api.main:app --reload); /api calls are proxied to it.
export default defineConfig({
  plugins: [vue()],
  server: { port: 5173, proxy: { '/api': 'http://localhost:8000' } },
})
