import { copy } from "@/lib/copy";

export type LocalizationMethodApi = "grad_cam" | "input_saliency" | null;

export type AgentReportApi = {
  id: string;
  name: string;
  status: "completed" | "skipped" | "error";
  score: number | null;
  summary: string;
  findings: string[];
  limitations: string[];
  duration_ms?: number | null;
  error?: string | null;
  evidence?: Record<string, unknown>;
};

export type AgenticExplainSection = { title: string; body: string };

export type AnalyzeResultForExplain = {
  label: string;
  label_index: number;
  confidence_percent: number;
  prob_fake: number;
  prob_real: number;
  preprocessing: string;
  heatmap_png_base64: string | null;
  overlay_png_base64: string | null;
  localization_method?: LocalizationMethodApi;
  /** Present only on /api/analyze/agentic responses. */
  mode?: string;
  crew_engine?: string;
  verdict?: string;
  risk_level?: string;
  needs_human_review?: boolean;
  summary?: string;
  contradictions?: string[];
  agents?: AgentReportApi[];
  explain_sections?: AgenticExplainSection[];
  fusion_breakdown?: Record<string, unknown>;
  investigation_log?: string[];
  investigation_ms?: number;
  image_sha256?: string;
  evidence?: Record<string, unknown>;
  confidence_limited_by_quality?: boolean;
};

function pct(x: number): string {
  return (x * 100).toFixed(2);
}

export function buildExplainSections(
  result: AnalyzeResultForExplain
): { title: string; body: string }[] {
  if (result.explain_sections && result.explain_sections.length > 0) {
    return result.explain_sections.map((s) => ({ title: s.title, body: s.body }));
  }
  const conf = result.confidence_percent.toFixed(2);
  const pf = pct(result.prob_fake);
  const pr = pct(result.prob_real);
  const idx = result.label_index;
  const label = result.label;
  const hasMap = Boolean(result.heatmap_png_base64);
  const method = result.localization_method;

  const prepNote =
    result.preprocessing === "training_match"
      ? "Preprocessing matched training: RGB to BGR, 128x128, float32 pixels in 0-255."
      : `Preprocessing flag from server: ${result.preprocessing}.`;

  const detectionBody =
    `The on-device model picked **${label}** for this upload (${conf}% confidence on that label). ` +
    `Estimated chance synthetic: ${pf}%. Estimated chance authentic: ${pr}%. The two add to 100%. ${prepNote}`;

  let spatialBody: string;
  if (hasMap && method === "grad_cam") {
    spatialBody =
      `The heatmap shows where the model looked when it chose “${label}.” ` +
      `Warm areas mattered most to that decision. They are not proof of editing—especially on authentic photos, background and clothing often glow brightest.`;
  } else if (hasMap && method === "input_saliency") {
    spatialBody =
      "A fallback sensitivity map was used (grad-CAM was unavailable). Same idea: where pixels influenced the score—not proof of tampering.";
  } else if (hasMap) {
    spatialBody =
      "Warm areas show what influenced this AI’s answer. They are not a map of forged pixels.";
  } else {
    spatialBody =
      "No heatmap was saved. The verdict and percentages above still come from a full model pass.";
  }

  const uncertaintyBody =
    "Scores reflect this one file and this model. They can miss new fakes or flag odd but real photos. Use other evidence when the decision is important.";

  return [
    { title: copy.explain.secThisRun, body: detectionBody },
    { title: copy.explain.secSpatial, body: spatialBody },
    { title: copy.explain.secUncertainty, body: uncertaintyBody },
  ];
}
