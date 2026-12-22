/** API shape from POST /api/analyze — shared by upload flow, results UI, and PDF. */

import type { AgentReportApi } from "@/lib/explainNarrative";

type AudioVerdict = "Real speech" | "Fake speech" | "Inconclusive speech type";

export type AudioResponse = {
  media_type: "audio";
  filename: string;
  sha256: string;
  duration_ms: number;
  investigation_ms: number;
  verdict: AudioVerdict;
  confidence: "Limited" | "Moderate" | "High";
  needs_human_review: boolean;
  summary: string;
  contradictions: string[];
  agents: AgentReportApi[];
  segments: {
    start_ms: number;
    end_ms: number;
    verdict: AudioVerdict;
    score: number | null;
  }[];
  charts: Record<string, string>;
};

export type MediaResponse = AnalyzeResponse | AudioResponse;

export type AnalyzeResponse = {
  media_type?: "image";
  label: string;
  label_index: number;
  confidence_percent: number;
  prob_fake: number;
  prob_real: number;
  preprocessing: string;
  localization_method?: "grad_cam" | "input_saliency" | null;
  heatmap_png_base64: string | null;
  overlay_png_base64: string | null;
  mode?: string;
  crew_engine?: string;
  verdict?:
    | "likely_ai_generated"
    | "likely_face_manipulated"
    | "likely_authentic"
    | "needs_human_review";
  risk_level?: "low" | "medium" | "high" | "unknown";
  needs_human_review?: boolean;
  summary?: string;
  contradictions?: string[];
  agents?: AgentReportApi[];
  evidence?: Record<string, unknown>;
  explain_sections?: { title: string; body: string }[];
  investigation_log?: string[];
  image_sha256?: string;
  investigation_ms?: number;
  fusion_breakdown?: Record<string, unknown>;
  confidence_limited_by_quality?: boolean;
};
