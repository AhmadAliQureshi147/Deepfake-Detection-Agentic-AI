import { jsPDF } from "jspdf";
import type { AudioResponse } from "./analysisTypes";
import { audioCaution, audioWarnings, segmentLabel, timestamp } from "./audioReport";

import { buildExplainSections, type AnalyzeResultForExplain } from "./explainNarrative";
import { copy } from "./copy";
import {
  agentStatusLabel,
  buildC2paParagraph,
  buildFilteredFileDetails,
  cleanReportText,
  collectForensicImages,
  formatCrewEngine,
  getAgentEmbeddedDetails,
  getAgentNotFoundLines,
  getVerdictDisplay,
  getVisibleAgents,
  scoreBadge,
  type ForensicImageItem,
} from "./reportContent";

export type AnalysisPdfInput = {
  fileName: string;
  verdictLine: string;
  confidencePercent: number;
  probFake: number;
  probReal: number;
  preprocessing: string;
  heatmapBase64: string | null;
  overlayBase64: string | null;
  inputImageBase64?: string | null;
  inputImageMime?: "JPEG" | "PNG";
  isSyntheticVerdict?: boolean;
  analysisResult: AnalyzeResultForExplain;
};

const COL = {
  ink: [15, 23, 42] as [number, number, number],
  muted: [71, 85, 105] as [number, number, number],
  line: [226, 232, 240] as [number, number, number],
  panel: [248, 250, 252] as [number, number, number],
  headerBg: [55, 48, 163] as [number, number, number],
  headerBg2: [79, 70, 229] as [number, number, number],
  rose: [225, 29, 72] as [number, number, number],
  emerald: [5, 150, 105] as [number, number, number],
  canvasBg: [241, 245, 249] as [number, number, number],
};

function sanitizePdfText(s: string): string {
  return s
    .replace(/\u2192/g, "->")
    .replace(/\u2014/g, "-")
    .replace(/\u2013/g, "-")
    .replace(/\u00d7/g, "x")
    .replace(/\u2202/g, "d")
    .replace(/\u201c|\u201d/g, '"')
    .replace(/\u2018|\u2019/g, "'")
    .replace(/\u2026/g, "...")
    .replace(/\u00b0/g, " deg")
    .replace(/\u00a0/g, " ");
}

function setFill(doc: jsPDF, rgb: [number, number, number]) {
  doc.setFillColor(rgb[0], rgb[1], rgb[2]);
}

function setDraw(doc: jsPDF, rgb: [number, number, number]) {
  doc.setDrawColor(rgb[0], rgb[1], rgb[2]);
}

function setText(doc: jsPDF, rgb: [number, number, number]) {
  doc.setTextColor(rgb[0], rgb[1], rgb[2]);
}

function ensureSpace(doc: jsPDF, y: number, needMm: number, pageW: number, pageH: number): number {
  if (y + needMm <= pageH - 18) return y;
  doc.addPage();
  drawContinuationHeader(doc, pageW);
  return 16;
}

function drawContinuationHeader(doc: jsPDF, pageW: number): number {
  setFill(doc, COL.headerBg);
  doc.rect(0, 0, pageW, 11, "F");
  doc.setFont("helvetica", "bold");
  doc.setFontSize(8);
  doc.setTextColor(255, 255, 255);
  doc.text(sanitizePdfText(`${copy.report.title} (continued)`), 14, 7.5);
  setText(doc, COL.ink);
  return 16;
}

function drawReportHeader(doc: jsPDF, pageW: number, fileName: string): number {
  const headerH = 36;
  setFill(doc, COL.headerBg);
  doc.rect(0, 0, pageW, headerH, "F");
  setFill(doc, COL.headerBg2);
  doc.rect(pageW - 36, 0, 36, headerH, "F");
  doc.setFont("helvetica", "bold");
  doc.setFontSize(7);
  doc.setTextColor(199, 210, 254);
  doc.text(sanitizePdfText(copy.results.title.toUpperCase()), 14, 9);
  doc.setFontSize(16);
  doc.setTextColor(255, 255, 255);
  doc.text(sanitizePdfText(copy.report.title), 14, 17);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(8);
  doc.setTextColor(199, 210, 254);
  doc.text(sanitizePdfText(`File: ${fileName}`), 14, 24);
  setText(doc, COL.ink);
  return headerH + 8;
}

function drawSectionHeading(
  doc: jsPDF,
  margin: number,
  y: number,
  pageW: number,
  pageH: number,
  title: string,
): number {
  y = ensureSpace(doc, y, 10, pageW, pageH);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(11);
  setText(doc, COL.ink);
  doc.text(sanitizePdfText(title), margin, y);
  setDraw(doc, COL.line);
  doc.setLineWidth(0.2);
  doc.line(margin, y + 2, pageW - margin, y + 2);
  return y + 8;
}

function drawSubheading(doc: jsPDF, margin: number, y: number, maxW: number, title: string): number {
  doc.setFont("helvetica", "bold");
  doc.setFontSize(8.5);
  setText(doc, COL.muted);
  const lines = doc.splitTextToSize(sanitizePdfText(title), maxW);
  doc.text(lines, margin, y);
  return y + lines.length * 4 + 3;
}

function drawBodyPanel(
  doc: jsPDF,
  margin: number,
  y: number,
  maxW: number,
  pageW: number,
  pageH: number,
  body: string,
): number {
  const lines = doc.splitTextToSize(sanitizePdfText(body), maxW - 8);
  const lineH = 4;
  const boxH = 8 + lines.length * lineH;
  y = ensureSpace(doc, y, boxH + 4, pageW, pageH);
  setFill(doc, COL.panel);
  setDraw(doc, COL.line);
  doc.roundedRect(margin, y, maxW, boxH, 2, 2, "FD");
  doc.setFont("helvetica", "normal");
  doc.setFontSize(8.5);
  setText(doc, COL.ink);
  doc.text(lines, margin + 4, y + 6);
  return y + boxH + 5;
}

function drawProbBar(
  doc: jsPDF,
  margin: number,
  y: number,
  maxW: number,
  label: string,
  pct: number,
  barColor: [number, number, number],
): number {
  doc.setFont("helvetica", "normal");
  doc.setFontSize(8.5);
  setText(doc, COL.ink);
  doc.text(sanitizePdfText(label), margin, y);
  doc.setFont("helvetica", "bold");
  doc.text(`${pct.toFixed(1)}%`, margin + maxW - 16, y);
  const barY = y + 2.5;
  const barH = 3.8;
  setFill(doc, [241, 245, 249]);
  doc.roundedRect(margin, barY, maxW, barH, 0.8, 0.8, "F");
  const fillW = Math.max(0, (maxW * Math.min(100, pct)) / 100);
  setFill(doc, barColor);
  doc.roundedRect(margin, barY, fillW, barH, 0.8, 0.8, "F");
  return barY + barH + 7;
}

function drawLabelValueGrid(
  doc: jsPDF,
  margin: number,
  y: number,
  maxW: number,
  pageW: number,
  pageH: number,
  sectionTitle: string,
  pairs: { label: string; value: string }[],
): number {
  if (pairs.length === 0) return y;
  y = drawSubheading(doc, margin, y, maxW, sectionTitle);
  const colW = maxW / 2 - 2;
  let rowY = y;
  for (let i = 0; i < pairs.length; i += 2) {
    const left = pairs[i]!;
    const right = pairs[i + 1];
    const leftLines = doc.splitTextToSize(sanitizePdfText(left.value), colW - 4);
    const rightLines = right
      ? doc.splitTextToSize(sanitizePdfText(right.value), colW - 4)
      : [];
    const blockH = 10 + Math.max(leftLines.length, rightLines.length) * 3.8;
    rowY = ensureSpace(doc, rowY, blockH + 2, pageW, pageH);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(7.5);
    setText(doc, COL.muted);
    doc.text(sanitizePdfText(left.label), margin, rowY);
    if (right) {
      doc.text(sanitizePdfText(right.label), margin + colW + 4, rowY);
    }
    doc.setFont("courier", "normal");
    doc.setFontSize(8);
    setText(doc, COL.ink);
    doc.text(leftLines, margin, rowY + 4);
    if (right) {
      doc.text(rightLines, margin + colW + 4, rowY + 4);
    }
    rowY += blockH;
  }
  return rowY + 4;
}

function drawNumberedLog(
  doc: jsPDF,
  margin: number,
  y: number,
  maxW: number,
  pageW: number,
  pageH: number,
  lines: string[],
): number {
  y = drawSubheading(doc, margin, y, maxW, copy.agentic.investigationLogTitle);
  for (let i = 0; i < lines.length; i++) {
    const line = `${String(i + 1).padStart(2, "0")}  ${lines[i]}`;
    y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, line);
  }
  return y;
}

function drawAgentCardPdf(
  doc: jsPDF,
  margin: number,
  y: number,
  maxW: number,
  pageW: number,
  pageH: number,
  agent: import("./explainNarrative").AgentReportApi,
  sourceAgents: import("./explainNarrative").AgentReportApi[],
  isCrewManager: boolean,
): number {
  const status = agentStatusLabel(agent.status);
  const head = `${agent.name}  |  ${status}`;
  y = drawSubheading(doc, margin, y, maxW, head);
  if (isCrewManager) {
    y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, copy.agentic.crewManagerSubtitle);
  }
  if (agent.summary) {
    y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, agent.summary);
  }
  const metrics = `${copy.agentic.scoreLabel}: ${scoreBadge(agent.score)}    ${copy.agentic.durationLabel}: ${typeof agent.duration_ms === "number" ? `${agent.duration_ms} ms` : "-"}`;
  y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, metrics);

  if (agent.findings.length > 0) {
    y = drawSubheading(doc, margin, y, maxW, copy.agentic.findingsTitle);
    for (const f of agent.findings) {
      y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, `- ${cleanReportText(f)}`);
    }
  }

  const details = getAgentEmbeddedDetails(agent, sourceAgents);
  if (details.length > 0) {
    y = drawSubheading(doc, margin, y, maxW, copy.agentic.metadataDetailsTitle);
    for (const d of details) {
      y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, d);
    }
  }

  const notFound = getAgentNotFoundLines(agent, sourceAgents);
  if (notFound.length > 0) {
    y = drawSubheading(doc, margin, y, maxW, copy.agentic.notFoundInImageTitle);
    for (const line of notFound) {
      y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, `· ${line}`);
    }
  }

  if (agent.limitations.length > 0) {
    y = drawSubheading(doc, margin, y, maxW, "Notes");
    for (const line of agent.limitations) {
      y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, line);
    }
  }

  if (agent.error && agent.status === "error") {
    y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, agent.error);
  }

  return y + 3;
}

function addImageBlockFitted(
  doc: jsPDF,
  label: string,
  base64: string,
  format: "PNG" | "JPEG",
  margin: number,
  y: number,
  maxW: number,
  boxOuterH: number,
  pageW: number,
  pageH: number,
): number {
  y = ensureSpace(doc, y, boxOuterH + 18, pageW, pageH);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(8.5);
  setText(doc, COL.muted);
  doc.text(sanitizePdfText(label), margin, y);
  y += 4.5;
  const pad = 1.2;
  const innerW = maxW - 2 * pad;
  const innerH = boxOuterH - 2 * pad;
  const dataUri = `data:image/${format === "JPEG" ? "jpeg" : "png"};base64,${base64}`;
  setDraw(doc, COL.line);
  doc.roundedRect(margin, y, maxW, boxOuterH, 2, 2, "S");
  setFill(doc, COL.canvasBg);
  doc.roundedRect(margin + pad, y + pad, innerW, innerH, 1, 1, "F");
  try {
    const props = doc.getImageProperties(dataUri);
    const iw = props.width || 1;
    const ih = props.height || 1;
    const aspect = iw / ih;
    let drawW = innerW;
    let drawH = drawW / aspect;
    if (drawH > innerH) {
      drawH = innerH;
      drawW = drawH * aspect;
    }
    const x0 = margin + pad + (innerW - drawW) / 2;
    const y0 = y + pad + (innerH - drawH) / 2;
    doc.addImage(dataUri, format, x0, y0, drawW, drawH);
  } catch {
    doc.setFont("helvetica", "italic");
    doc.setFontSize(8.5);
    setText(doc, COL.muted);
    doc.text("Figure could not be embedded.", margin + pad + 3, y + pad + innerH / 2);
  }
  return y + boxOuterH + 8;
}

function drawFooter(doc: jsPDF, pageW: number, pageH: number) {
  setDraw(doc, COL.line);
  doc.setLineWidth(0.12);
  doc.line(14, pageH - 14, pageW - 14, pageH - 14);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(6.5);
  setText(doc, COL.muted);
  doc.text(
    "Automated analysis document - retain and distribute according to your organisation's policy.",
    14,
    pageH - 9,
  );
}

export function buildAudioPdfDoc(result: AudioResponse): jsPDF {
  const doc = new jsPDF({ unit: "mm", format: "a4" });
  const w = doc.internal.pageSize.getWidth();
  const h = doc.internal.pageSize.getHeight();
  let y = drawReportHeader(doc, w, result.filename);

  function text(value: string, bold = false) {
    doc.setFont("helvetica", bold ? "bold" : "normal");
    doc.setFontSize(bold ? 11 : 9);
    for (const line of doc.splitTextToSize(sanitizePdfText(value), w - 28)) {
      y = ensureSpace(doc, y, bold ? 12 : 5, w, h);
      doc.setFont("helvetica", bold ? "bold" : "normal");
      doc.setFontSize(bold ? 11 : 9);
      doc.text(line, 14, y);
      y += 5;
    }
    y += 1;
  }

  text(`GUARD Audio: ${result.verdict} - ${result.confidence} confidence`, true);
  text(`Duration: ${timestamp(result.duration_ms)} | Analysis: ${result.investigation_ms} ms`);
  text(`SHA-256: ${result.sha256}`);
  text(result.summary);
  for (const warning of audioWarnings(result)) text(`Warning: ${warning}`);
  text(audioCaution);
  for (const [title, png] of Object.entries(result.charts)) {
    y = addImageBlockFitted(doc, title, png, "PNG", 14, y, w - 28, 80, w, h);
  }
  if (result.segments.length) text("Audio segments", true);
  for (const segment of result.segments) text(segmentLabel(segment));
  for (const agent of result.agents) {
    y += 3;
    text(`${agent.name} - ${agent.status}${agent.score == null ? "" : ` | Score ${agent.score}`}`, true);
    text(agent.summary);
    if (agent.error) text(`Error: ${agent.error}`);
    for (const finding of agent.findings) text(`Finding: ${finding}`);
    for (const limit of agent.limitations) text(`Limitation: ${limit}`);
  }
  for (let page = 1; page <= doc.getNumberOfPages(); page++) {
    doc.setPage(page);
    drawFooter(doc, w, h);
  }
  return doc;
}

export function buildAnalysisPdfDoc(input: AnalysisPdfInput): jsPDF {
  const result = input.analysisResult;
  const doc = new jsPDF({ unit: "mm", format: "a4" });
  const pageW = doc.internal.pageSize.getWidth();
  const pageH = doc.internal.pageSize.getHeight();
  const margin = 14;
  const maxW = pageW - 2 * margin;

  const verdict = getVerdictDisplay(result);
  const explainSections = buildExplainSections(result);
  const fileDetails = buildFilteredFileDetails(result, input.fileName);
  const c2paText = buildC2paParagraph(result);
  const sourceAgents = result.agents ?? [];
  const visibleAgents = getVisibleAgents(sourceAgents);
  const previewOk = Boolean(input.inputImageBase64);
  const forensicImages: ForensicImageItem[] = collectForensicImages(
    result,
    input.inputImageBase64 && input.inputImageMime
      ? { previewBase64: input.inputImageBase64, previewMime: input.inputImageMime }
      : null,
    previewOk,
  );

  let y = drawReportHeader(doc, pageW, input.fileName);

  if (result.confidence_limited_by_quality) {
    y = drawSubheading(doc, margin, y, maxW, copy.agentic.qualityLimitedTitle);
    y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, copy.agentic.qualityLimitedBody);
  }

  // --- Detection summary (matches UI order) ---
  y = drawSectionHeading(doc, margin, y, pageW, pageH, copy.report.stepSummary);

  y = drawSubheading(doc, margin, y, maxW, verdict.title);
  y = drawBodyPanel(
    doc,
    margin,
    y,
    maxW,
    pageW,
    pageH,
    `${copy.results.confidence} ${input.confidencePercent.toFixed(2)}%`,
  );

  y = drawProbBar(doc, margin, y, maxW, copy.results.probFake, verdict.barFake, COL.rose);
  y = drawProbBar(doc, margin, y, maxW, copy.results.probReal, verdict.barReal, COL.emerald);

  if (result.investigation_ms != null) {
    y = drawBodyPanel(
      doc,
      margin,
      y,
      maxW,
      pageW,
      pageH,
      `Investigation time: ${(result.investigation_ms / 1000).toFixed(2)}s`,
    );
  }

  if (fileDetails.length > 0) {
    y = drawLabelValueGrid(
      doc,
      margin,
      y,
      maxW,
      pageW,
      pageH,
      "File & metadata details",
      fileDetails,
    );
  }

  if (result.investigation_log && result.investigation_log.length > 0) {
    y = drawNumberedLog(doc, margin, y, maxW, pageW, pageH, result.investigation_log);
  }

  if (c2paText) {
    y = drawSubheading(doc, margin, y, maxW, "Content credentials (C2PA)");
    y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, c2paText);
  }

  // --- Evidence modules ---
  if (visibleAgents.length > 0) {
    y = drawSectionHeading(doc, margin, y, pageW, pageH, copy.report.stepAgents);
    y = drawSubheading(doc, margin, y, maxW, copy.agentic.title);
    y = drawBodyPanel(
      doc,
      margin,
      y,
      maxW,
      pageW,
      pageH,
      `${copy.agentic.engineLabel}: ${formatCrewEngine(result.crew_engine)}`,
    );

    const fusedVerdict = result.verdict
      ? copy.agentic.verdicts[result.verdict as keyof typeof copy.agentic.verdicts] ??
        result.verdict
      : "-";
    const riskText = result.risk_level
      ? copy.agentic.riskLevels[result.risk_level as keyof typeof copy.agentic.riskLevels] ??
        result.risk_level
      : "-";
    y = drawSubheading(doc, margin, y, maxW, copy.agentic.verdictLabel);
    y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, fusedVerdict);
    y = drawBodyPanel(
      doc,
      margin,
      y,
      maxW,
      pageW,
      pageH,
      `${copy.agentic.riskLabel}: ${riskText}`,
    );

    y = drawSubheading(doc, margin, y, maxW, copy.agentic.summaryLabel);
    y = drawBodyPanel(
      doc,
      margin,
      y,
      maxW,
      pageW,
      pageH,
      result.summary || copy.agentic.noFindings,
    );

    if (result.needs_human_review) {
      y = drawSubheading(doc, margin, y, maxW, copy.agentic.humanReviewTitle);
      y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, copy.agentic.humanReviewBody);
    }

    if (result.contradictions && result.contradictions.length > 0) {
      y = drawSubheading(doc, margin, y, maxW, copy.agentic.contradictionsTitle);
      for (const c of result.contradictions) {
        y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, `- ${c}`);
      }
    }

    for (const agent of visibleAgents) {
      y = drawAgentCardPdf(
        doc,
        margin,
        y,
        maxW,
        pageW,
        pageH,
        agent,
        sourceAgents,
        agent.id === "crew_manager",
      );
    }
  }

  // --- Where the model looked ---
  y = drawSectionHeading(doc, margin, y, pageW, pageH, copy.report.stepLocalization);
  y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, copy.localization.body);
  y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, copy.localization.readingTheMap);
  y = drawSubheading(doc, margin, y, maxW, copy.localization.fidelityTitle);
  y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, copy.localization.fidelity);

  y = drawSubheading(doc, margin, y, maxW, copy.localization.galleryTitle);
  if (forensicImages.length > 0) {
    for (const img of forensicImages) {
      y = addImageBlockFitted(
        doc,
        img.title,
        img.base64,
        img.format,
        margin,
        y,
        maxW,
        52,
        pageW,
        pageH,
      );
    }
  } else {
    y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, copy.localization.heatmapUnavailable);
  }

  // --- How to read the results ---
  y = drawSectionHeading(doc, margin, y, pageW, pageH, copy.report.stepExplain);
  y = drawSubheading(doc, margin, y, maxW, copy.explain.title);
  for (const sec of explainSections) {
    y = drawSubheading(doc, margin, y, maxW, sec.title);
    y = drawBodyPanel(doc, margin, y, maxW, pageW, pageH, sec.body);
  }

  const pageCount = doc.getNumberOfPages();
  for (let p = 1; p <= pageCount; p++) {
    doc.setPage(p);
    drawFooter(doc, pageW, pageH);
  }

  return doc;
}

export function downloadAnalysisPdf(input: AnalysisPdfInput): void {
  const doc = buildAnalysisPdfDoc(input);
  const safe = input.fileName.replace(/[^a-zA-Z0-9._-]+/g, "_").slice(0, 80);
  doc.save(`image-deepfake-report-${safe || "image"}.pdf`);
}

export async function blobUrlToBase64Parts(
  blobUrl: string,
): Promise<{ base64: string; mime: "JPEG" | "PNG" } | null> {
  try {
    const res = await fetch(blobUrl);
    const blob = await res.blob();
    const type = blob.type.toLowerCase();
    const dataUrl = await new Promise<string>((resolve, reject) => {
      const fr = new FileReader();
      fr.onload = () => resolve(fr.result as string);
      fr.onerror = reject;
      fr.readAsDataURL(blob);
    });
    const m = dataUrl.match(/^data:image\/(jpeg|png);base64,(.+)$/i);
    if (m) {
      return { mime: m[1].toLowerCase() === "jpeg" ? "JPEG" : "PNG", base64: m[2] };
    }
    if (type.includes("jpeg") || type.includes("jpg")) {
      const b64 = dataUrl.split(",")[1];
      if (b64) return { mime: "JPEG", base64: b64 };
    }
    if (type.includes("png")) {
      const b64 = dataUrl.split(",")[1];
      if (b64) return { mime: "PNG", base64: b64 };
    }
  } catch {
    /* ignore */
  }
  return null;
}
