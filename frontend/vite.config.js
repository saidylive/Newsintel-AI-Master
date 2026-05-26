import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// In Docker the backend is reachable via the service name, not localhost.
// Set VITE_BACKEND_HOST=backend in docker-compose; defaults to localhost for local dev.
const BACKEND = process.env.VITE_BACKEND_HOST
  ? `http://${process.env.VITE_BACKEND_HOST}:8000`
  : 'http://localhost:8000'

export default defineConfig({
  plugins: [react()],
  server: {
    host: '0.0.0.0',
    port: process.env.PORT ? parseInt(process.env.PORT) : 3000,
    proxy: {
      '/staging':   { target: BACKEND, changeOrigin: true },
      '/analytics': { target: BACKEND, changeOrigin: true },
      '/audit':     { target: BACKEND, changeOrigin: true },
    },
  },
})
