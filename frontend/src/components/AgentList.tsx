"use client";

import { copy } from "@/lib/copy";
import { notFoundInThisImage } from "@/lib/agentNotInImage";
import type { AgentReportApi } from "@/lib/explainNarrative";
import {
  applyNoiseSharpnessMerge,
  NOISE_SHARPNESS_CARD_ID,
  NOISE_SHARPNESS_SOURCE_IDS,
} from "@/lib/mergeNoiseSharpnessCard";

const STATUS_TONE: Record<AgentReportApi["status"], string> = {
  completed: "border-emerald-500/30 bg-emerald-950/20 text-emerald-200",
  skipped: "border-slate-500/30 bg-slate-900/40 text-slate-300",
  error: "border-rose-500/30 bg-rose-950/30 text-rose-200",
};

function statusLabel(status: AgentReportApi["status"]): string {
  return copy.agentic.agentStatus[status] ?? status;
}

function scoreBadge(score: number | null): string {
  if (score === null || Number.isNaN(score)) return "-";
  return `${(score * 100).toFixed(0)}%`;
}

function cleanText(text: string): string {
  return text
    .replace(/^#{1,6}\s*/gm, "")
    .replace(/\*\*/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function objectValue(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
}

function textValue(value: unknown): string | null {
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

const FORENSIC_SUBSET_SKIP = new Set([
  "EXIF:DateTimeOriginal",
  "EXIF:CreateDate",
  "EXIF:ModifyDate",
  "File:FileModifyDate",
  "GPS:GPSLatitude",
  "GPS:GPSLongitude",
]);

function metadataDetails(agent: AgentReportApi): string[] {
  if (agent.id !== "metadata" || !agent.evidence) return [];
  const evidence = agent.evidence as Record<string, unknown>;
  const rows: string[] = [];
  if (typeof evidence.true_mime === "string" && evidence.true_mime) {
    rows.push(`MIME: ${evidence.true_mime}`);
  }
  if (typeof evidence.identify === "string" && evidence.identify) {
    rows.push(`Container: ${evidence.identify}`);
  }
  if (typeof evidence.software === "string" && evidence.software) {
    rows.push(`Software: ${evidence.software}`);
  }
  const camera = evidence.camera as Record<string, unknown> | undefined;
  if (camera && (camera.make || camera.model)) {
    rows.push(`Camera: ${String(camera.make ?? "")} ${String(camera.model ?? "")}`.trim());
  }
  if (typeof evidence.digital_source_type === "string" && evidence.digital_source_type) {
    rows.push(`Digital source: ${evidence.digital_source_type}`);
  }
  if (typeof evidence.metadata_ai_tier === "string" && evidence.metadata_ai_tier !== "none") {
    rows.push(`Metadata AI signal tier: ${evidence.metadata_ai_tier}`);
  }
  const aiHits = evidence.ai_metadata_hits as Record<string, unknown> | undefined;
  if (aiHits?.strong && Array.isArray(aiHits.strong) && aiHits.strong.length > 0) {
    rows.push(`AI tool match (strong): ${(aiHits.strong as string[]).join(", ")}`);
  }
  if (aiHits?.ambiguous && Array.isArray(aiHits.ambiguous) && aiHits.ambiguous.length > 0) {
    rows.push(`AI token match (weak): ${(aiHits.ambiguous as string[]).join(", ")}`);
  }
  const capture = evidence.capture_profile as Record<string, unknown> | undefined;
  if (capture?.lens) {
    rows.push(`Lens: ${String(capture.lens)}`);
  }
  const loc = evidence.location_profile as Record<string, unknown> | undefined;
  if (loc) {
    const place = ["location", "city", "state", "country"]
      .map((k) => loc[k])
      .filter((v) => v != null && String(v).trim() !== "")
      .join(", ");
    if (place) rows.push(`Place tags: ${place}`);
  }
  const wf = evidence.workflow_indicators as Record<string, unknown> | undefined;
  if (wf?.metadata_stripped === true) {
    rows.push("Workflow: metadata stripped or minimal");
  }
  if (wf?.editor_detected === true) {
    rows.push("Workflow: editor software in metadata");
  }
  if (wf?.workflow_json_in_metadata === true) {
    rows.push("Workflow: ComfyUI-style JSON in metadata");
  }
  if (typeof evidence.iptc_keywords === "string" && evidence.iptc_keywords) {
    rows.push(`IPTC keywords: ${evidence.iptc_keywords}`);
  }
  const gps = evidence.gps_coordinates as Record<string, unknown> | undefined;
  if (gps && typeof gps.display === "string" && gps.display.trim()) {
    rows.push(`${copy.metadata.embeddedGpsLabel}: ${gps.display}`);
  } else if (gps && gps.lat != null && gps.lon != null) {
    rows.push(
      `${copy.metadata.embeddedGpsLabel}: ${String(gps.lat)}, ${String(gps.lon)}`,
    );
  } else {
    rows.push(
      `${copy.metadata.embeddedGpsLabel}: ${copy.metadata.embeddedGpsAbsent}`,
    );
  }
  if (typeof evidence.metadata_key_count === "number") {
    rows.push(`Metadata keys: ${evidence.metadata_key_count}`);
  }
  const dates = evidence.date_candidates as Record<string, unknown> | undefined;
  if (dates) {
    const order = [
      "date_time_original",
      "create_date",
      "modify_date",
      "file_modify_date",
    ] as const;
    const dateParts = order
      .filter((k) => dates[k] != null && String(dates[k]).trim() !== "")
      .map(
        (k) =>
          `${copy.metadata.dateLabels[k] ?? k}: ${String(dates[k])}`,
      );
    if (dateParts.length > 0) {
      rows.push(...dateParts);
    }
  }
  const subset = evidence.forensic_metadata as Record<string, unknown> | undefined;
  if (subset) {
    const subsetParts = Object.entries(subset)
      .filter(([k, v]) => !FORENSIC_SUBSET_SKIP.has(k) && v != null && String(v).trim() !== "")
      .slice(0, 8)
      .map(([k, v]) => `${k}=${String(v)}`);
    rows.push(...subsetParts);
  }
  const c2pa = evidence.c2pa as Record<string, unknown> | undefined;
  if (c2pa && c2pa.available === true) {
    const mc = c2pa.manifest_count;
    rows.push(
      `C2PA manifests: ${typeof mc === "number" ? String(mc) : "0"}`
    );
  }
  return rows;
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

function imageQualityDetails(agent: AgentReportApi): string[] {
  if (agent.id !== "image_quality" || !agent.evidence) return [];
  return imageQualityDetailsFromEvidence(agent.evidence as Record<string, unknown>);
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

function visualForensicsDetails(agent: AgentReportApi): string[] {
  if (agent.id !== "visual_forensics" || !agent.evidence) return [];
  return visualForensicsDetailsFromEvidence(agent.evidence as Record<string, unknown>);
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

function faceRegionDetails(agent: AgentReportApi): string[] {
  if (agent.id !== "face_region" || !agent.evidence) return [];
  return faceRegionDetailsFromEvidence(agent.evidence as Record<string, unknown>);
}

function noiseSharpnessDetails(agent: AgentReportApi): string[] {
  if (agent.id !== NOISE_SHARPNESS_CARD_ID || !agent.evidence) return [];
  const vf = objectValue(agent.evidence.visual_forensics);
  const fr = objectValue(agent.evidence.face_region);
  return [
    ...visualForensicsDetailsFromEvidence(vf),
    ...faceRegionDetailsFromEvidence(fr),
  ];
}

/** Agent cards hidden from the evidence-modules grid (analysis still runs server-side). */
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

const CREW_MANAGER_ID = "crew_manager";

function AgentCard({
  agent: a,
  details,
  notFound,
  highlight,
}: {
  agent: AgentReportApi;
  details: string[];
  notFound: string[];
  highlight?: boolean;
}) {
  const tone = highlight
    ? "border-violet-500/35 bg-violet-950/25 text-violet-100"
    : STATUS_TONE[a.status] ?? STATUS_TONE.skipped;
  return (
    <article
      className={`rounded-xl border p-4 ring-1 ${highlight ? "ring-violet-400/25" : "ring-white/5"} ${tone}`}
    >
      <header className="mb-2 flex items-center justify-between gap-3">
        <h4 className="text-sm font-bold text-white">{a.name}</h4>
        <span className="rounded-full border border-white/15 bg-slate-950/40 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-slate-200">
          {statusLabel(a.status)}
        </span>
      </header>
      <p className="text-xs text-slate-300">{a.summary}</p>
      <div className="mt-3 flex items-center gap-3 text-[11px] text-slate-400">
        <span>
          <span className="font-semibold text-slate-300">{copy.agentic.scoreLabel}:</span>{" "}
          <span className="font-mono">{scoreBadge(a.score)}</span>
        </span>
        {typeof a.duration_ms === "number" ? (
          <span>
            <span className="font-semibold text-slate-300">{copy.agentic.durationLabel}:</span>{" "}
            <span className="font-mono">{a.duration_ms} ms</span>
          </span>
        ) : null}
      </div>
      {a.findings.length > 0 ? (
        <div className="mt-3">
          <p className="text-[10px] font-bold uppercase tracking-widest text-indigo-300/80">
            {copy.agentic.findingsTitle}
          </p>
          <ul className="mt-1 space-y-1 text-xs text-slate-300">
            {a.findings.map((f, i) => (
              <li key={i} className="flex gap-2">
                <span className="text-slate-500">-</span>
                <span>{cleanText(f)}</span>
              </li>
            ))}
          </ul>
        </div>
      ) : null}
      {details.length > 0 ? (
        <div className="mt-3 rounded-lg border border-white/10 bg-slate-950/35 p-3">
          <p className="text-[10px] font-bold uppercase tracking-widest text-slate-400">
            {copy.agentic.metadataDetailsTitle}
          </p>
          <ul className="mt-1 space-y-1 text-xs text-slate-300">
            {details.map((d) => (
              <li key={d}>{d}</li>
            ))}
          </ul>
        </div>
      ) : null}
      {notFound.length > 0 ? (
        <div className="mt-3 rounded-lg border border-slate-600/40 bg-slate-950/50 p-3">
          <p className="text-[10px] font-bold uppercase tracking-widest text-slate-400">
            {copy.agentic.notFoundInImageTitle}
          </p>
          <ul className="mt-1 space-y-1 text-xs text-slate-400">
            {notFound.map((line, i) => (
              <li key={i} className="flex gap-2">
                <span className="text-slate-500">·</span>
                <span>{line}</span>
              </li>
            ))}
          </ul>
        </div>
      ) : null}
          {a.error && a.status === "error" ? (
            <p className="mt-3 rounded border border-rose-500/30 bg-rose-950/20 px-2 py-1 text-[11px] text-rose-200">
              {a.error}
            </p>
          ) : null}
          {a.limitations.length > 0 ? (
            <div className="mt-3 rounded-lg border border-slate-600/40 bg-slate-950/50 p-3">
              <p className="text-[10px] font-bold uppercase tracking-widest text-slate-400">
                Notes
              </p>
              <ul className="mt-1 space-y-1 text-xs text-slate-400">
                {a.limitations.map((line, i) => (
                  <li key={i}>{line}</li>
                ))}
              </ul>
            </div>
          ) : null}
    </article>
  );
}

export function AgentList({ agents }: { agents: AgentReportApi[] }) {
  const sourceAgents = agents || [];
  const visibleAgents = applyNoiseSharpnessMerge(sourceAgents)
    .filter((a) => !HIDDEN_AGENT_IDS.has(a.id))
    .sort((a, b) => (AGENT_ORDER[a.id] ?? 50) - (AGENT_ORDER[b.id] ?? 50));

  const crewManager = visibleAgents.find((a) => a.id === CREW_MANAGER_ID);
  const workerAgents = visibleAgents.filter((a) => a.id !== CREW_MANAGER_ID);

  if (visibleAgents.length === 0) {
    return (
      <p className="rounded-xl border border-white/10 bg-slate-950/40 p-4 text-sm text-slate-400">
        {copy.agentic.noFindings}
      </p>
    );
  }
  const cardProps = (a: AgentReportApi) => {
    const details =
      a.id === NOISE_SHARPNESS_CARD_ID
        ? noiseSharpnessDetails(a)
        : [
            ...metadataDetails(a),
            ...imageQualityDetails(a),
            ...visualForensicsDetails(a),
            ...faceRegionDetails(a),
          ];
    const notFound =
      a.id === NOISE_SHARPNESS_CARD_ID
        ? sourceAgents
            .filter((src) => NOISE_SHARPNESS_SOURCE_IDS.has(src.id))
            .flatMap((src) => notFoundInThisImage(src))
        : notFoundInThisImage(a);
    return { details, notFound };
  };

  return (
    <div className="space-y-4">
      {crewManager ? (
        <div className="space-y-2">
          <p className="text-[10px] font-bold uppercase tracking-widest text-violet-300/90">
            {copy.agentic.crewManagerTitle}
          </p>
          <p className="text-[11px] text-slate-400">{copy.agentic.crewManagerSubtitle}</p>
          <AgentCard agent={crewManager} highlight {...cardProps(crewManager)} />
        </div>
      ) : null}
      <div className="grid gap-3 md:grid-cols-2">
        {workerAgents.map((a) => (
          <AgentCard key={a.id} agent={a} {...cardProps(a)} />
        ))}
      </div>
    </div>
  );
}
