/** @type {import('next').NextConfig} */
const apiBackend = process.env.API_BACKEND_URL || "http://127.0.0.1:8000";

const nextConfig = {
  output: "standalone",
  async rewrites() {
    return [
      { source: "/api/:path*", destination: `${apiBackend}/api/:path*` },
      { source: "/health", destination: `${apiBackend}/health` },
    ];
  },
};

export default nextConfig;
