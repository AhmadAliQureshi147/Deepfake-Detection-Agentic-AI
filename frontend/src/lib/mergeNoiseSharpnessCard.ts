import type { AgentReportApi } from "@/lib/explainNarrative";

/** Backend agents combined into one report card (analysis still runs separately). */
export const NOISE_SHARPNESS_SOURCE_IDS = new Set(["visual_forensics", "face_region"]);

export const NOISE_SHARPNESS_CARD_ID = "noise_sharpness";
export const NOISE_SHARPNESS_CARD_NAME = "Noise and Sharpness Analysis Agent";

function mergedStatus(sources: AgentReportApi[]): AgentReportApi["status"] {
  if (sources.some((s) => s.status === "error")) return "error";
  if (sources.some((s) => s.status === "completed")) return "completed";
  if (sources.every((s) => s.status === "skipped")) return "skipped";
  return "skipped";
}

function mergedScore(sources: AgentReportApi[]): number | null {
  const scores = sources
    .map((s) => s.score)
    .filter((v): v is number => v != null && !Number.isNaN(v));
  return scores.length > 0 ? Math.max(...scores) : null;
}

function mergedDuration(sources: AgentReportApi[]): number | null {
  const parts = sources
    .map((s) => s.duration_ms)
    .filter((v): v is number => typeof v === "number" && !Number.isNaN(v));
  return parts.length > 0 ? parts.reduce((a, b) => a + b, 0) : null;
}

function buildMergedCard(sources: AgentReportApi[]): AgentReportApi {
  const summaries = sources.map((s) => s.summary?.trim()).filter(Boolean);
  const errors = sources.map((s) => s.error?.trim()).filter(Boolean);
  return {
    id: NOISE_SHARPNESS_CARD_ID,
    name: NOISE_SHARPNESS_CARD_NAME,
    status: mergedStatus(sources),
    score: mergedScore(sources),
    summary: summaries.join(" "),
    findings: sources.flatMap((s) => s.findings ?? []),
    limitations: Array.from(new Set(sources.flatMap((s) => s.limitations ?? []))),
    duration_ms: mergedDuration(sources),
    error: errors.length > 0 ? errors.join("; ") : null,
    evidence: Object.fromEntries(
      sources.map((s) => [s.id, s.evidence ?? {}]),
    ),
  };
}

/** Replace visual_forensics + face_region cards with a single merged card. */
export function applyNoiseSharpnessMerge(agents: AgentReportApi[]): AgentReportApi[] {
  const list = agents ?? [];
  const sources = list.filter((a) => NOISE_SHARPNESS_SOURCE_IDS.has(a.id));
  if (sources.length === 0) {
    return list.filter((a) => !NOISE_SHARPNESS_SOURCE_IDS.has(a.id));
  }
  const rest = list.filter((a) => !NOISE_SHARPNESS_SOURCE_IDS.has(a.id));
  return [...rest, buildMergedCard(sources)];
}
