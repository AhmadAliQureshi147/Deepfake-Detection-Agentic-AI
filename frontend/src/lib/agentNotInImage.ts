import type { AgentReportApi } from "@/lib/explainNarrative";
import { copy } from "@/lib/copy";

function objectValue(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
}

function textValue(value: unknown): string | null {
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

function numValue(value: unknown): number | null {
  if (typeof value === "number" && !Number.isNaN(value)) return value;
  return null;
}

/**
 * Plain-language list of what was NOT present in this specific upload.
 * Does not include generic model/API caveats.
 */
export function notFoundInThisImage(agent: AgentReportApi): string[] {
  if (agent.status === "skipped") {
    const hint =
      agent.error ||
      agent.limitations.find((l) => /not installed|not configured|unavailable/i.test(l)) ||
      agent.limitations[0];
    return [hint ? `Check did not run: ${hint}` : "This check did not run for this image."];
  }
  if (agent.status === "error") {
    if (
      agent.id === "crew_manager" &&
      agent.summary &&
      !agent.summary.toLowerCase().includes("unavailable")
    ) {
      return [];
    }
    return [
      agent.error
        ? `Check failed: ${agent.error}`
        : "This check failed for this image.",
    ];
  }

  const e = objectValue(agent.evidence);
  const lines: string[] = [];

  switch (agent.id) {
    case "local_model": {
      const hasMap =
        Boolean(textValue(e.heatmap_png_base64)) ||
        agent.findings.some((f) => /grad_cam|saliency|heatmap|attribution/i.test(f));
      if (!hasMap) {
        lines.push("Attention heatmap — not produced for this image.");
      }
      break;
    }
    case "metadata": {
      const gps = objectValue(e.gps_coordinates);
      const hasGps =
        Boolean(textValue(gps.display)) ||
        (gps.lat != null &&
          gps.lon != null &&
          String(gps.lat).trim() !== "" &&
          String(gps.lon).trim() !== "");
      if (!hasGps) {
        lines.push("GPS location — not found in this image.");
      }
      const camera = objectValue(e.camera);
      if (!textValue(camera.make) && !textValue(camera.model)) {
        lines.push("Camera make/model — not found in metadata.");
      }
      const dates = objectValue(e.date_candidates);
      const hasCaptureDate = ["date_time_original", "create_date", "modify_date"].some(
        (k) => dates[k] != null && String(dates[k]).trim() !== "",
      );
      if (!hasCaptureDate) {
        lines.push("Capture date/time — not found in metadata.");
      }
      const tier = e.metadata_ai_tier;
      if (tier === "none" || tier == null || tier === undefined) {
        lines.push("AI tool names in metadata — not found.");
      }
      const c2pa = objectValue(e.c2pa);
      if (c2pa.available !== true) {
        lines.push("C2PA content credentials — not found in this file.");
      } else if (numValue(c2pa.manifest_count) === 0) {
        lines.push("Signed C2PA manifest — not found.");
      }
      break;
    }
    case "ocr": {
      const text = textValue(e.text);
      if (!text) {
        lines.push("Readable visible text — not detected in this image.");
      } else if (text.length < 3) {
        lines.push("Long readable sentences — not detected (only stray characters).");
      }
      break;
    }
    case "face_region": {
      const count = numValue(e.faces_detected);
      if (count === 0) {
        lines.push("Face — not detected in this image.");
      }
      break;
    }
    case "sightengine": {
      const gen =
        numValue(e.genai_score) ??
        numValue(e.ai_generated_score) ??
        numValue(e.type_ai_generated);
      const deepfake = numValue(e.deepfake_score) ?? numValue(e.type_deepfake);
      if ((gen == null || gen < 0.25) && (deepfake == null || deepfake < 0.25)) {
        lines.push("Strong online AI / face-swap signal — not detected.");
      }
      const ocrText = textValue(e.ocr_text);
      if (!ocrText) {
        lines.push("Words in image (online reader) — not detected.");
      } else if (ocrText.length < 3) {
        lines.push("Long readable sentences (online) — not detected (only stray characters).");
      }
      break;
    }
    case "visual_forensics": {
      if (/no strong/i.test(agent.summary || "")) {
        lines.push("Strong synthetic visual artifacts — not detected.");
      }
      break;
    }
    case "image_quality": {
      const flags = objectValue(e.quality_flags);
      const anyFlag = Object.values(flags).some((v) => v === true);
      if (!anyFlag) {
        lines.push(
          "Serious quality problems (very low resolution / extreme compression) — not flagged.",
        );
      }
      break;
    }
    case "evidence_fusion":
    case "crew_manager":
    case "report_writer":
      break;
    default:
      break;
  }

  return lines;
}

export function notFoundSectionTitle(): string {
  return copy.agentic.notFoundInImageTitle;
}
