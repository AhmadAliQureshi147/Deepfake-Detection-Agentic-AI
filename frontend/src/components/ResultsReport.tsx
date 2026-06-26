"use client";

import Link from "next/link";
import { type ReactNode, useCallback, useMemo } from "react";
import { AgentList } from "@/components/AgentList";
import { ForensicImageCard } from "@/components/ForensicImageCard";
import type { AnalyzeResponse } from "@/lib/analysisTypes";
import { copy } from "@/lib/copy";
import { buildExplainSections } from "@/lib/explainNarrative";
import { downloadAnalysisPdf } from "@/lib/pdfReport";
import {
  buildC2paParagraph,
  buildFilteredFileDetails,
  collectForensicImages,
  forensicImageDataUri,
  formatCrewEngine,
  getVerdictDisplay,
} from "@/lib/reportContent";
import {
  clearAnalysisSession,
  sessionMatchesResult,
  type StoredAnalysisMeta,
} from "@/lib/sessionAnalysis";

function SectionTitle({ children }: { children: ReactNode }) {
  return (
    <h2 className="border-b border-white/10 pb-2 text-sm font-bold uppercase tracking-[0.2em] text-indigo-200/90">
      {children}
    </h2>
  );
}

export function ResultsReport({
  result,
  meta,
  previewMismatch = false,
}: {
  result: AnalyzeResponse;
  meta: StoredAnalysisMeta | null;
  previewMismatch?: boolean;
}) {
  const previewOk =
    !previewMismatch && sessionMatchesResult(meta, result);
  const verdict = useMemo(() => {
    const v = getVerdictDisplay(result);
    let tone = v.isFake ? "text-rose-300" : "text-emerald-300";
    if (v.needsReview) tone = "text-amber-300";
    return { ...v, tone };
  }, [result]);

  const explainSections = useMemo(
    () => buildExplainSections(result),
    [result],
  );

  const onDownloadPdf = useCallback(() => {
    downloadAnalysisPdf({
      fileName: meta?.fileName ?? "image",
      verdictLine: verdict.title ?? result.label,
      confidencePercent: result.confidence_percent,
      probFake: result.prob_fake,
      probReal: result.prob_real,
      preprocessing: result.preprocessing,
      heatmapBase64: result.heatmap_png_base64,
      overlayBase64: result.overlay_png_base64,
      inputImageBase64: previewOk ? meta?.previewBase64 : null,
      inputImageMime: previewOk ? meta?.previewMime : undefined,
      isSyntheticVerdict: verdict.isFake,
      analysisResult: result,
    });
  }, [meta, previewOk, result, verdict.isFake, verdict.title]);

  const showAgents = Boolean(result.agents && result.agents.length > 0);
  const qualityLimited = Boolean(result.confidence_limited_by_quality);

  const filteredFileDetails = useMemo(
    () => buildFilteredFileDetails(result, meta?.fileName ?? "image"),
    [result, meta?.fileName],
  );

  const forensicImages = useMemo(() => {
    return collectForensicImages(result, meta, previewOk).map((item) => ({
      title: item.title,
      src: forensicImageDataUri(item),
    }));
  }, [result, meta, previewOk]);

  const c2paText = useMemo(() => buildC2paParagraph(result), [result]);
  return (
    <div className="relative flex flex-col gap-8">
      <div
        aria-hidden
        className="pointer-events-none absolute inset-0 -z-10 overflow-hidden rounded-none opacity-90"
      >
        <div className="absolute -left-1/4 top-0 h-[420px] w-[70%] rounded-full bg-indigo-600/20 blur-[100px]" />
        <div className="absolute -right-1/4 bottom-0 h-[380px] w-[60%] rounded-full bg-violet-600/15 blur-[90px]" />
      </div>

      <header className="sticky top-0 z-10 flex flex-col gap-4 border-b border-white/10 bg-slate-950/90 pb-6 backdrop-blur-md">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <span className="inline-flex w-fit items-center rounded-full border border-white/10 bg-white/5 px-3 py-1 text-xs font-medium uppercase tracking-widest text-indigo-200/90">
            {copy.results.title}
          </span>
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => void onDownloadPdf()}
              className="rounded-lg border border-amber-400/30 bg-gradient-to-r from-amber-500/15 to-orange-500/10 px-4 py-2 text-sm font-semibold text-amber-50 shadow-sm ring-1 ring-amber-500/20 transition hover:from-amber-500/25 hover:to-orange-500/15"
            >
              {copy.upload.downloadPdf}
            </button>
            <Link
              href="/"
              onClick={() => clearAnalysisSession()}
              className="text-sm font-medium text-indigo-300 underline-offset-4 hover:text-indigo-200 hover:underline"
            >
              {copy.report.newAnalysis}
            </Link>
          </div>
        </div>
        <div className="space-y-2">
          <h1 className="text-2xl font-bold tracking-tight text-white md:text-3xl">
            {copy.report.title}
          </h1>
          {meta?.fileName ? (
            <p className="text-xs text-slate-500">
              File:{" "}
              <span className="font-mono text-slate-400">{meta.fileName}</span>
            </p>
          ) : null}
        </div>
      </header>

      <article className="space-y-12 rounded-2xl border border-white/10 bg-slate-900/50 p-6 shadow-2xl shadow-indigo-950/40 ring-1 ring-white/5 backdrop-blur-sm md:p-8">
        {previewMismatch ? (
          <div className="rounded-xl border border-amber-400/40 bg-amber-950/30 px-4 py-3">
            <p className="text-xs font-bold uppercase tracking-widest text-amber-200">
              Photo preview mismatch
            </p>
            <p className="mt-2 text-sm leading-relaxed text-amber-100/90">
              {copy.errors.previewMismatch}
            </p>
          </div>
        ) : null}
        {qualityLimited ? (
          <div className="rounded-xl border border-amber-400/40 bg-amber-950/30 px-4 py-4">
            <p className="text-xs font-bold uppercase tracking-widest text-amber-200">
              {copy.agentic.qualityLimitedTitle}
            </p>
            <p className="mt-2 text-sm leading-relaxed text-amber-100/90">
              {copy.agentic.qualityLimitedBody}
            </p>
          </div>
        ) : null}
        <section className="space-y-6">
          <SectionTitle>{copy.report.stepSummary}</SectionTitle>
          <div
            className={`rounded-xl border px-5 py-4 ${
              verdict.needsReview
                ? "border-amber-500/30 bg-gradient-to-br from-amber-950/40 to-slate-900/40"
                : verdict.isFake
                  ? "border-rose-500/25 bg-gradient-to-br from-rose-950/50 to-slate-900/40"
                  : "border-emerald-500/25 bg-gradient-to-br from-emerald-950/40 to-slate-900/40"
            }`}
          >
            <p className={`text-xl font-bold md:text-2xl ${verdict.tone}`}>
              {verdict.title}
            </p>
            <p className="mt-2 text-sm text-slate-400">
              {copy.results.confidence}{" "}
              <span className="font-mono text-lg font-semibold text-white">
                {result.confidence_percent.toFixed(2)}%
              </span>
            </p>
          </div>

          <div className="space-y-4">
            <div>
              <div className="mb-2 flex justify-between text-xs font-medium text-slate-400">
                <span>{copy.results.probFake}</span>
                <span className="font-mono text-rose-200">
                  {verdict.barFake}%
                </span>
              </div>
              <div className="h-2.5 overflow-hidden rounded-full bg-slate-800/80 ring-1 ring-white/5">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-rose-600 to-rose-400 shadow-[0_0_12px_rgba(244,63,94,0.35)]"
                  style={{ width: `${verdict.barFake}%` }}
                />
              </div>
            </div>
            <div>
              <div className="mb-2 flex justify-between text-xs font-medium text-slate-400">
                <span>{copy.results.probReal}</span>
                <span className="font-mono text-emerald-200">
                  {verdict.barReal}%
                </span>
              </div>
              <div className="h-2.5 overflow-hidden rounded-full bg-slate-800/80 ring-1 ring-white/5">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-emerald-600 to-emerald-400 shadow-[0_0_12px_rgba(52,211,153,0.3)]"
                  style={{ width: `${verdict.barReal}%` }}
                />
              </div>
            </div>
          </div>

          {result.investigation_ms != null ? (
            <p className="text-xs text-slate-500">
              Investigation time:{" "}
              <span className="font-mono text-slate-300">
                {(result.investigation_ms / 1000).toFixed(2)}s
              </span>
            </p>
          ) : null}

          {filteredFileDetails.length > 0 ? (
            <div className="rounded-xl border border-white/10 bg-slate-950/40 p-4">
              <h3 className="text-xs font-bold uppercase tracking-widest text-slate-500">
                File & metadata details
              </h3>
              <dl className="mt-3 grid gap-2 text-xs md:grid-cols-2">
                {filteredFileDetails.map(({ label, value }) => (
                  <div key={label} className="space-y-0.5">
                    <dt className="font-semibold text-slate-400">{label}</dt>
                    <dd className="break-all font-mono text-slate-200">{value}</dd>
                  </div>
                ))}
              </dl>
            </div>
          ) : null}

          {result.investigation_log && result.investigation_log.length > 0 ? (
            <div className="rounded-xl border border-white/10 bg-slate-950/40 p-4">
              <h3 className="text-xs font-bold uppercase tracking-widest text-slate-500">
                {copy.agentic.investigationLogTitle}
              </h3>
              <ol className="mt-3 space-y-1 text-xs text-slate-300">
                {result.investigation_log.map((line, i) => (
                  <li key={`${i}-${line.slice(0, 16)}`} className="flex gap-2">
                    <span className="font-mono text-slate-500">
                      {String(i + 1).padStart(2, "0")}
                    </span>
                    <span>{line}</span>
                  </li>
                ))}
              </ol>
            </div>
          ) : null}

          {c2paText ? (
            <div className="rounded-xl border border-white/10 bg-slate-950/40 p-4">
              <h3 className="text-xs font-bold uppercase tracking-widest text-slate-500">
                Content credentials (C2PA)
              </h3>
              <p className="mt-2 text-xs text-slate-300">{c2paText}</p>
            </div>
          ) : null}
        </section>

        {showAgents ? (
          <section className="space-y-5 border-t border-white/10 pt-10 text-sm leading-relaxed text-slate-300">
            <SectionTitle>{copy.report.stepAgents}</SectionTitle>
            <header className="space-y-1">
              <h3 className="text-xs font-bold uppercase tracking-widest text-slate-500">
                {copy.agentic.title}
              </h3>
              <p className="text-xs text-slate-500">
                <span className="font-semibold text-slate-400">
                  {copy.agentic.engineLabel}:
                </span>{" "}
                <span className="font-mono text-slate-400">
                  {formatCrewEngine(result.crew_engine)}
                </span>
              </p>
            </header>

            <div className="grid gap-3 md:grid-cols-2">
              <div className="rounded-xl border border-indigo-500/25 bg-gradient-to-br from-indigo-950/40 to-slate-900/40 p-4">
                <p className="text-[10px] font-bold uppercase tracking-widest text-indigo-300/80">
                  {copy.agentic.verdictLabel}
                </p>
                <p className="mt-1 text-base font-semibold text-white">
                  {result.verdict
                    ? copy.agentic.verdicts[result.verdict] ?? result.verdict
                    : "-"}
                </p>
                <p className="mt-2 text-xs text-slate-400">
                  <span className="font-semibold text-slate-300">
                    {copy.agentic.riskLabel}:
                  </span>{" "}
                  {result.risk_level
                    ? copy.agentic.riskLevels[result.risk_level] ??
                      result.risk_level
                    : "-"}
                </p>
              </div>
              <div className="rounded-xl border border-white/10 bg-slate-950/40 p-4">
                <p className="text-[10px] font-bold uppercase tracking-widest text-slate-400">
                  {copy.agentic.summaryLabel}
                </p>
                <p className="mt-1 text-xs text-slate-200">
                  {result.summary || copy.agentic.noFindings}
                </p>
              </div>
            </div>

            {result.needs_human_review ? (
              <div className="rounded-xl border border-amber-400/40 bg-amber-950/25 p-4">
                <p className="text-xs font-bold uppercase tracking-widest text-amber-200">
                  {copy.agentic.humanReviewTitle}
                </p>
                <p className="mt-1 text-xs text-amber-100/90">
                  {copy.agentic.humanReviewBody}
                </p>
              </div>
            ) : null}

            {result.contradictions && result.contradictions.length > 0 ? (
              <div className="rounded-xl border border-rose-500/25 bg-rose-950/15 p-4">
                <p className="text-xs font-bold uppercase tracking-widest text-rose-200">
                  {copy.agentic.contradictionsTitle}
                </p>
                <ul className="mt-2 space-y-1 text-xs text-rose-100/90">
                  {result.contradictions.map((c, i) => (
                    <li key={i} className="flex gap-2">
                      <span className="text-rose-400">-</span>
                      <span>{c}</span>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}

            <AgentList agents={result.agents!} />
          </section>
        ) : null}

        <section className="space-y-4 border-t border-white/10 pt-10 text-sm leading-relaxed text-slate-300">
          <SectionTitle>{copy.report.stepLocalization}</SectionTitle>
          <p className="rounded-lg border border-white/5 bg-slate-950/40 p-4">
            {copy.localization.body}
          </p>
          <p className="rounded-lg border border-indigo-500/20 bg-indigo-950/20 p-4 text-slate-300">
            {copy.localization.readingTheMap}
          </p>
          <div className="rounded-xl border border-emerald-500/20 bg-emerald-950/15 p-4">
            <h4 className="text-xs font-bold uppercase tracking-wide text-emerald-300/90">
              {copy.localization.fidelityTitle}
            </h4>
            <p className="mt-2 text-slate-300">{copy.localization.fidelity}</p>
          </div>
          <h3 className="text-xs font-bold uppercase tracking-widest text-indigo-200/90">
            {copy.localization.galleryTitle}
          </h3>
          {forensicImages.length > 0 ? (
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {forensicImages.map((img) => (
                <ForensicImageCard
                  key={img.title}
                  title={img.title}
                  src={img.src}
                />
              ))}
            </div>
          ) : (
            <p className="rounded-lg border border-white/10 bg-slate-950/30 p-4 text-xs text-slate-400">
              {copy.localization.heatmapUnavailable}
            </p>
          )}
        </section>

        <section className="space-y-4 border-t border-white/10 pt-10 text-sm leading-relaxed text-slate-300">
          <SectionTitle>{copy.report.stepExplain}</SectionTitle>
          <h3 className="text-xs font-bold uppercase tracking-widest text-slate-500">
            {copy.explain.title}
          </h3>
          {explainSections.map((sec) => (
            <div
              key={sec.title}
              className="space-y-2 rounded-xl border border-white/10 bg-slate-950/40 p-4 ring-1 ring-white/5"
            >
              <h4 className="text-xs font-bold uppercase tracking-wide text-indigo-300/90">
                {sec.title}
              </h4>
              <p className="text-slate-300">{sec.body}</p>
            </div>
          ))}
        </section>
      </article>

      <div className="flex justify-center border-t border-white/10 pt-6">
        <button
          type="button"
          onClick={() => void onDownloadPdf()}
          className="rounded-lg border border-amber-400/30 bg-gradient-to-r from-amber-500/15 to-orange-500/10 px-5 py-2.5 text-sm font-semibold text-amber-50 shadow-sm ring-1 ring-amber-500/20 transition hover:from-amber-500/25 hover:to-orange-500/15"
        >
          {copy.upload.downloadPdf}
        </button>
      </div>
    </div>
  );
}
