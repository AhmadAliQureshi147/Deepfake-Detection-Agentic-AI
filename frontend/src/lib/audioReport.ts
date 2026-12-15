import type { AudioResponse } from "./analysisTypes";

export function timestamp(ms: number) {
  const minutes = Math.floor(ms / 60000);
  const seconds = ((ms % 60000) / 1000).toFixed(3).padStart(6, "0");
  return `${minutes}:${seconds}`;
}

export function segmentLabel(segment: AudioResponse["segments"][number]) {
  const score = segment.score == null ? "" : ` · Score ${segment.score}`;
  return `${timestamp(segment.start_ms)} – ${timestamp(segment.end_ms)} · ${segment.verdict}${score}`;
}

export function audioWarnings(result: AudioResponse) {
  return [
    ...(result.needs_human_review ? ["Human review recommended."] : []),
    ...result.contradictions,
  ];
}

export const audioCaution =
  "This automated assessment is not proof of authenticity. Each check uses its own scale; scores are not necessarily risk probabilities.";
