/**
 * Single source of truth for report text/structure shared by the results UI and PDF export.
 */
import type { AnalyzeResultForExplain } from "@/lib/explainNarrative";
import { notFoundInThisImage } from "@/lib/agentNotInImage";
import type { AgentReportApi } from "@/lib/explainNarrative";
import { copy } from "@/lib/copy";
import {
  applyNoiseSharpnessMerge,
  NOISE_SHARPNESS_CARD_ID,
  NOISE_SHARPNESS_SOURCE_IDS,
} from "@/lib/mergeNoiseSharpnessCard";
import type { StoredAnalysisMeta } from "@/lib/sessionAnalysis";

const DATE_CANDIDATE_ORDER = [
  "date_time_original",
  "create_date",
  "modify_date",
  "file_modify_date",
] as const;

const HIDDEN_AGENT_IDS = new Set(["metadata"]);

const AGENT_ORDER: Record<string, number> = {
  crew_manager: 0,
  local_model: 1,
  sightengine: 2,
  ocr: 3,
  image_quality: 4,
  [NOISE_SHARPNESS_CARD_ID]: 5,
  evidence_fusion: 6,
  report_writer: 7,
};

function objectValue(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
}

function textValue(value: unknown): string | null {
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

export function cleanReportText(text: string): string {
  return text
    .replace(/^#{1,6}\s*/gm, "")
    .replace(/\*\*/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

export function formatCrewEngine(crewEngine?: string | null): string {
  if (crewEngine?.startsWith("crewai_")) {
    return `agentic AI (${crewEngine.replace("crewai_", "")})`;
  }
  if (crewEngine === "deterministic_with_supervisor") {
    return "forensic agents + supervisor";
  }
  if (crewEngine === "deterministic_fallback") {
    return "forensic agents only";
  }
  return crewEngine ?? "deterministic";
}

export type VerdictDisplay = {
  title: string;
  isFake: boolean;
  needsReview: boolean;
  barFake: number;
  barReal: number;
};

export function getVerdictDisplay(result: AnalyzeResultForExplain): VerdictDisplay {
  const fused = result.verdict;
  const isFake =
    fused === "likely_ai_generated" ||
    fused === "likely_face_manipulated" ||
    (fused == null && result.label.toLowerCase() === "fake");
  const needsReview = fused === "needs_human_review";
  let title: string = isFake ? copy.results.fake : copy.results.real;
  if (fused && copy.agentic.verdicts[fused as keyof typeof copy.agentic.verdicts]) {
    title = copy.agentic.verdicts[fused as keyof typeof copy.agentic.verdicts];
  }
  return {
    title,
    isFake,
    needsReview,
    barFake: Math.round(result.prob_fake * 1000) / 10,
    barReal: Math.round(result.prob_real * 1000) / 10,
  };
}

export function buildFilteredFileDetails(
  result: AnalyzeResultForExplain,
  fileName: string,
): { label: string; value: string }[] {
  const evidence = objectValue(result.evidence);
  const metadata = objectValue(evidence.metadata);
  const localModel = objectValue(evidence.local_model);
  const localProv = objectValue(localModel.provenance);
  const metadataComplete = Boolean(
    result.agents?.some((a) => a.id === "metadata" && a.status === "completed"),
  );
  const dateCandidates = objectValue(metadata.date_candidates);
  const gpsCoords = objectValue(metadata.gps_coordinates);
  const hasGpsCoords =
    gpsCoords.lat != null &&
    gpsCoords.lon != null &&
    String(gpsCoords.lat).trim() !== "" &&
    String(gpsCoords.lon).trim() !== "";
  const gpsDisplay =
    textValue(objectValue(metadata.gps_coordinates).display) ??
    (hasGpsCoords ? `${String(gpsCoords.lat)}, ${String(gpsCoords.lon)}` : null);

  const fileRows: [string, string | null][] = [
    ["Filename", fileName],
    ["SHA-256", result.image_sha256 ?? null],
    ["MIME", textValue(metadata.true_mime)],
    ["Container", textValue(metadata.identify)],
    ["Software", textValue(metadata.software)],
    ["Digital source", textValue(metadata.digital_source_type)],
    [
      "Metadata signal tier",
      metadata.metadata_ai_tier && metadata.metadata_ai_tier !== "none"
        ? String(metadata.metadata_ai_tier)
        : null,
    ],
  ];
  const rows: { label: string; value: string | null }[] = fileRows.map(([label, value]) => ({
    label,
    value,
  }));

  const locProf = objectValue(metadata.location_profile);
  const placeLine = ["location", "city", "state", "country"]
    .map((k) => textValue(locProf[k]))
    .filter(Boolean)
    .join(", ");
  if (placeLine) rows.push({ label: "Place (metadata)", value: placeLine });
  if (textValue(metadata.perceptual_hash)) {
    rows.push({ label: "Perceptual hash", value: textValue(metadata.perceptual_hash) });
  }
  const capProf = objectValue(metadata.capture_profile);
  if (textValue(capProf.lens)) {
    rows.push({ label: "Lens", value: textValue(capProf.lens) });
  }
  for (const key of DATE_CANDIDATE_ORDER) {
    const raw = dateCandidates[key];
    if (raw != null && String(raw).trim() !== "") {
      const label = copy.metadata.dateLabels[key] ?? key;
      rows.push({ label, value: String(raw) });
    }
  }
  if (metadataComplete) {
    if (hasGpsCoords && gpsDisplay) {
      rows.push({ label: copy.metadata.embeddedGpsLabel, value: gpsDisplay });
    } else if (hasGpsCoords) {
      rows.push({
        label: copy.metadata.embeddedGpsLabel,
        value: `${String(gpsCoords.lat)}, ${String(gpsCoords.lon)}`,
      });
    } else {
      rows.push({
        label: copy.metadata.embeddedGpsLabel,
        value: copy.metadata.embeddedGpsAbsent,
      });
    }
  }
  rows.push(
    { label: "Model repo", value: textValue(localProv.model_repo_id) },
    { label: "Keras version", value: textValue(localProv.keras_version) },
  );

  return rows
    .filter((r): r is { label: string; value: string } => Boolean(r.value))
    .map((r) => ({ label: r.label, value: r.value! }));
}

export function buildC2paParagraph(result: AnalyzeResultForExplain): string | null {
  const c2pa = objectValue(objectValue(result.evidence).metadata).c2pa;
  const c2paObj = objectValue(c2pa);
  if (!c2paObj.available) return null;
  const count =
    typeof c2paObj.manifest_count === "number" ? c2paObj.manifest_count : null;
  return count && count > 0
    ? `Signed manifest(s) detected: ${count}.`
    : "No signed C2PA manifest detected in this file.";
}

export type ForensicImageItem = {
  title: string;
  base64: string;
  format: "PNG" | "JPEG";
};

export function mimeToImageFormat(mime?: string | null): "PNG" | "JPEG" {
  const m = (mime ?? "").toLowerCase();
  return m.includes("png") ? "PNG" : "JPEG";
}

export function forensicImageDataUri(item: ForensicImageItem): string {
  const subtype = item.format === "JPEG" ? "jpeg" : "png";
  return `data:image/${subtype};base64,${item.base64}`;
}

export function collectForensicImages(
  result: AnalyzeResultForExplain,
  meta: Pick<StoredAnalysisMeta, "previewBase64" | "previewMime"> | null,
  previewOk: boolean,
): ForensicImageItem[] {
  const items: ForensicImageItem[] = [];
  if (previewOk && meta?.previewBase64) {
    items.push({
      title: copy.localization.uploadedImage,
      base64: meta.previewBase64,
      format: mimeToImageFormat(meta.previewMime),
    });
  }
  if (result.heatmap_png_base64) {
    items.push({
      title: copy.localization.heatmap,
      base64: result.heatmap_png_base64,
      format: "PNG",
    });
  }
  if (result.overlay_png_base64) {
    items.push({
      title: copy.localization.overlay,
      base64: result.overlay_png_base64,
      format: "PNG",
    });
  }
  const evidence = objectValue(result.evidence);
  const face = objectValue(evidence.face_region);
  const visual = objectValue(evidence.visual_forensics);
  const faceOverlay = textValue(face.face_overlay_png_base64);
  const faceSaliency = textValue(face.face_saliency_png_base64);
  const elaMap = textValue(visual.ela_heatmap_png_base64);
  const noiseMap = textValue(visual.noise_residual_map_png_base64);
  if (faceOverlay) {
    items.push({ title: copy.localization.faceOverlay, base64: faceOverlay, format: "PNG" });
  }
  if (faceSaliency) {
    items.push({ title: copy.localization.faceSaliency, base64: faceSaliency, format: "PNG" });
  }
  if (elaMap) {
    items.push({ title: copy.localization.elaMap, base64: elaMap, format: "PNG" });
  }
  if (noiseMap) {
    items.push({ title: copy.localization.noiseMap, base64: noiseMap, format: "PNG" });
  }
  return items;
}

function imageQualityDetailsFromEvidence(e: Record<string, unknown>): string[] {
  const rows: string[] = [];
  if (typeof e.width === "number" && typeof e.height === "number") {
    rows.push(`Resolution: ${e.width}×${e.height}`);
  }
  if (typeof e.megapixels === "number") {
    rows.push(`Megapixels: ${Number(e.megapixels).toFixed(2)}`);
  }
  if (typeof e.bytes_per_pixel === "number") {
    rows.push(`Compression (bytes/pixel): ${Number(e.bytes_per_pixel).toFixed(3)}`);
  }
  if (typeof e.ela_mean_across_qualities === "number") {
    rows.push(`Re-encode ELA (mean): ${Number(e.ela_mean_across_qualities).toFixed(1)}`);
  }
  const flags = e.quality_flags as Record<string, unknown> | undefined;
  if (flags) {
    const on = Object.entries(flags)
      .filter(([, v]) => v === true)
      .map(([k]) => k.replace(/_/g, " "));
    if (on.length > 0) rows.push(`Flags: ${on.join(", ")}`);
  }
  return rows;
}

function visualForensicsDetailsFromEvidence(e: Record<string, unknown>): string[] {
  const rows: string[] = [];
  if (typeof e.ela_mean_abs_diff === "number") {
    rows.push(`ELA mean abs diff: ${Number(e.ela_mean_abs_diff).toFixed(4)}`);
  }
  if (typeof e.laplacian_variance === "number") {
    rows.push(`Laplacian sharpness: ${Number(e.laplacian_variance).toFixed(2)}`);
  }
  if (typeof e.noise_residual_std === "number") {
    rows.push(`Noise residual (std): ${Number(e.noise_residual_std).toFixed(4)}`);
  }
  if (typeof e.noise_consistency_proxy === "number") {
    rows.push(`Noise consistency: ${Number(e.noise_consistency_proxy).toFixed(4)}`);
  }
  if (typeof e.jpeg_block_grid_excess === "number") {
    rows.push(`JPEG block grid excess: ${Number(e.jpeg_block_grid_excess).toFixed(4)}`);
  }
  if (typeof e.fft_periodicity_score === "number") {
    rows.push(`FFT periodicity: ${Number(e.fft_periodicity_score).toFixed(4)}`);
  }
  if (e.double_jpeg_reencode_hint === true) {
    rows.push("Double JPEG / re-encode hint: yes");
  }
  return rows;
}

function faceRegionDetailsFromEvidence(e: Record<string, unknown>): string[] {
  const rows: string[] = [];
  if (typeof e.faces_detected === "number") {
    rows.push(`Faces detected: ${e.faces_detected}`);
  }
  if (typeof e.partial_faces_detected === "number" && e.partial_faces_detected > 0) {
    rows.push(`Partial/cropped faces: ${e.partial_faces_detected}`);
  }
  if (typeof e.small_faces_detected === "number" && e.small_faces_detected > 0) {
    rows.push(`Small faces: ${e.small_faces_detected}`);
  }
  return rows;
}

export function getAgentEmbeddedDetails(
  agent: AgentReportApi,
  sourceAgents: AgentReportApi[],
): string[] {
  if (agent.id === NOISE_SHARPNESS_CARD_ID && agent.evidence) {
    const vf = objectValue(agent.evidence.visual_forensics);
    const fr = objectValue(agent.evidence.face_region);
    return [...visualForensicsDetailsFromEvidence(vf), ...faceRegionDetailsFromEvidence(fr)];
  }
  if (agent.id === "image_quality" && agent.evidence) {
    return imageQualityDetailsFromEvidence(agent.evidence as Record<string, unknown>);
  }
  return [];
}

export function getAgentNotFoundLines(
  agent: AgentReportApi,
  sourceAgents: AgentReportApi[],
): string[] {
  if (agent.id === NOISE_SHARPNESS_CARD_ID) {
    return sourceAgents
      .filter((src) => NOISE_SHARPNESS_SOURCE_IDS.has(src.id))
      .flatMap((src) => notFoundInThisImage(src));
  }
  return notFoundInThisImage(agent);
}

export function getVisibleAgents(agents: AgentReportApi[]): AgentReportApi[] {
  return applyNoiseSharpnessMerge(agents)
    .filter((a) => !HIDDEN_AGENT_IDS.has(a.id))
    .sort((a, b) => (AGENT_ORDER[a.id] ?? 50) - (AGENT_ORDER[b.id] ?? 50));
}

export function agentStatusLabel(status: AgentReportApi["status"]): string {
  return copy.agentic.agentStatus[status] ?? status;
}

export function scoreBadge(score: number | null): string {
  if (score === null || Number.isNaN(score)) return "-";
  return `${(score * 100).toFixed(0)}%`;
}
