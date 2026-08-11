/** @type {import('next').NextConfig} */
const BACKEND = process.env.BACKEND_HOST
  ? `http://${process.env.BACKEND_HOST}:8000`
  : 'http://localhost:8000'

const nextConfig = {
  async rewrites() {
    return [
      { source: '/api/articles',           destination: `${BACKEND}/articles` },
      { source: '/api/articles/:path*',   destination: `${BACKEND}/articles/:path*` },
      { source: '/staging/:path*',      destination: `${BACKEND}/staging/:path*` },
      { source: '/analytics/:path*',    destination: `${BACKEND}/analytics/:path*` },
      { source: '/audit/pipeline',      destination: `${BACKEND}/audit/pipeline` },
      { source: '/pipeline/:path*',     destination: `${BACKEND}/pipeline/:path*` },
      { source: '/api/ml/:path*',        destination: `${BACKEND}/ml/:path*` },
      { source: '/api/events',           destination: `${BACKEND}/events` },
      { source: '/api/events/:path*',    destination: `${BACKEND}/events/:path*` },
      { source: '/api/kg',               destination: `${BACKEND}/kg` },
      { source: '/api/auth/:path*',      destination: `${BACKEND}/auth/:path*` },
      { source: '/api/admin/:path*',     destination: `${BACKEND}/admin/:path*` },
    ]
  },
}

module.exports = nextConfig
