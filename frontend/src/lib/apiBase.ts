/**
 * Base URL for browser → FastAPI calls (`/api/analyze`, etc.).
 *
 * In **development**, default is `http://127.0.0.1:8000` so requests skip the
 * Next.js dev rewrite proxy. Long agentic runs often hit **socket hang up /
 * ECONNRESET** when proxied through Next because the proxy closes idle sockets.
 *
 * In **production** builds, default is same-origin (`""`) so `fetch("/api/…")`
 * uses your reverse proxy / rewrites (see `next.config.mjs`).
 *
 * **Phone on Wi‑Fi:** open the UI as `http://<this-pc-lan-ip>:3000`. In the
 * browser we use `http://<same-host>:8000` for the API so the phone does not
 * call `127.0.0.1` (which would point at the phone). Next dev must listen on
 * all interfaces (`--hostname 0.0.0.0`); the API already uses `0.0.0.0:8000`.
 *
 * Override anytime: `NEXT_PUBLIC_API_URL=...` in `.env.local`.
 */
export function apiBase(): string {
  const u = process.env.NEXT_PUBLIC_API_URL;
  if (u !== undefined && String(u).trim() !== "") {
    return String(u).replace(/\/$/, "");
  }
  if (process.env.NODE_ENV === "development") {
    if (typeof window !== "undefined") {
      const host = window.location.hostname;
      if (host && host !== "localhost" && host !== "127.0.0.1") {
        return `http://${host}:8000`;
      }
    }
    return "http://127.0.0.1:8000";
  }
  return "";
}
