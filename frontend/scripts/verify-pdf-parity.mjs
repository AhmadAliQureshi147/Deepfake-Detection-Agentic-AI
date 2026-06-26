/**
 * Generate a PDF from /api/analyze JSON and check key report strings appear.
 * Usage: node scripts/verify-pdf-parity.mjs <analyze.json> [output.pdf]
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { execSync } from "node:child_process";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, "..");

async function loadModules() {
  const { register } = await import("tsx/esm/api");
  register();
  const pdf = await import(path.join(frontendRoot, "src/lib/pdfReport.ts"));
  const report = await import(path.join(frontendRoot, "src/lib/reportContent.ts"));
  const copy = await import(path.join(frontendRoot, "src/lib/copy.ts"));
  const explain = await import(path.join(frontendRoot, "src/lib/explainNarrative.ts"));
  return { pdf, report, copy, explain };
}

function imageToBase64(filePath) {
  const buf = fs.readFileSync(filePath);
  const ext = path.extname(filePath).toLowerCase();
  const mime = ext === ".png" ? "PNG" : "JPEG";
  return { base64: buf.toString("base64"), mime };
}

async function main() {
  const jsonPath = process.argv[2];
  const outPdf =
    process.argv[3] ||
    path.join(frontendRoot, ".tmp-verify-report.pdf");

  if (!jsonPath || !fs.existsSync(jsonPath)) {
    console.error("Usage: node scripts/verify-pdf-parity.mjs <analyze.json> [out.pdf]");
    process.exit(1);
  }

  const result = JSON.parse(fs.readFileSync(jsonPath, "utf8"));
  const { pdf, report, copy } = await loadModules();

  const verdict = report.getVerdictDisplay(result);
  const fileDetails = report.buildFilteredFileDetails(result, result.filename ?? "image");
  const c2pa = report.buildC2paParagraph(result);
  const visible = report.getVisibleAgents(result.agents ?? []);
  const explainSections = (await import(path.join(frontendRoot, "src/lib/explainNarrative.ts")))
    .buildExplainSections(result);

  let preview = null;
  const imagePath = process.env.VERIFY_IMAGE_PATH;
  if (imagePath && fs.existsSync(imagePath)) {
    preview = imageToBase64(imagePath);
  }

  const doc = pdf.buildAnalysisPdfDoc({
    fileName: result.filename ?? path.basename(imagePath ?? "image"),
    verdictLine: verdict.title,
    confidencePercent: result.confidence_percent ?? 0,
    probFake: result.prob_fake ?? 0,
    probReal: result.prob_real ?? 0,
    preprocessing: result.preprocessing ?? "",
    heatmapBase64: result.heatmap_png_base64 ?? null,
    overlayBase64: result.overlay_png_base64 ?? null,
    inputImageBase64: preview?.base64 ?? null,
    inputImageMime: preview?.mime,
    isSyntheticVerdict: verdict.isFake,
    analysisResult: result,
  });

  const buf = Buffer.from(doc.output("arraybuffer"));
  fs.mkdirSync(path.dirname(outPdf), { recursive: true });
  fs.writeFileSync(outPdf, buf);
  console.log("Wrote PDF:", outPdf, `(${buf.length} bytes)`);

  const mustHave = [
    copy.copy.report.stepSummary,
    copy.copy.report.stepAgents,
    copy.copy.report.stepLocalization,
    copy.copy.report.stepExplain,
    verdict.title,
    `${copy.copy.results.confidence}`,
    copy.copy.results.probFake,
    copy.copy.results.probReal,
    copy.copy.agentic.verdictLabel,
    copy.copy.agentic.summaryLabel,
    ...visible.slice(0, 3).map((a) => a.name),
    (result.summary || copy.copy.agentic.noFindings).slice(0, 48),
    copy.copy.localization.galleryTitle,
    ...explainSections.slice(0, 2).map((s) => s.title),
  ];
  if (fileDetails.length > 0) {
    mustHave.push("File & metadata details", fileDetails[0].label);
  }
  if (c2pa) mustHave.push("Content credentials (C2PA)", c2pa);

  let text = "";
  try {
    text = execSync(`pdftotext -q "${outPdf}" -`, { encoding: "utf8" });
  } catch {
    console.warn("pdftotext not installed; skipping text extraction checks");
    process.exit(0);
  }

  const missing = [];
  for (const needle of mustHave) {
    if (!needle || !text.includes(needle)) {
      missing.push(needle);
    }
  }

  if (missing.length > 0) {
    console.error("PDF missing expected UI strings:");
    for (const m of missing) console.error("  -", m);
    process.exit(1);
  }

  const banned = ["fusion breakdown", "executive summary", "We check the file on this device"];
  const foundBanned = banned.filter((b) => text.toLowerCase().includes(b.toLowerCase()));
  if (foundBanned.length > 0) {
    console.error("PDF contains removed sections:", foundBanned.join(", "));
    process.exit(1);
  }

  console.log("PDF parity check passed:", mustHave.filter(Boolean).length, "strings found");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
