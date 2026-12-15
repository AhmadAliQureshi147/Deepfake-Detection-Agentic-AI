"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";
import { ResultsReport } from "@/components/ResultsReport";
import { AudioReport } from "@/components/AudioReport";
import type { MediaResponse } from "@/lib/analysisTypes";
import { copy } from "@/lib/copy";
import {
  loadAnalysisSession,
  sessionMatchesResult,
  type StoredAnalysisMeta,
} from "@/lib/sessionAnalysis";

type LoadState =
  | { status: "loading" }
  | {
      status: "ready";
      result: MediaResponse;
      meta: StoredAnalysisMeta | null;
      previewMismatch: boolean;
      imagesMissing: boolean;
    }
  | { status: "missing" };

export function ResultsClient() {
  const searchParams = useSearchParams();
  const runId = searchParams.get("run");

  const [state, setState] = useState<LoadState>({ status: "loading" });

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      const { result, meta, mismatch, imagesMissing } =
        await loadAnalysisSession(runId);
      if (cancelled) return;
      if (!result) {
        setState({ status: "missing" });
        return;
      }
      setState({
        status: "ready",
        result,
        meta,
        previewMismatch: mismatch || !sessionMatchesResult(meta, result),
        imagesMissing,
      });
    })();
    return () => {
      cancelled = true;
    };
  }, [runId]);

  if (state.status === "loading") {
    return (
      <div className="flex min-h-[40vh] items-center justify-center text-sm text-slate-500">
        Loading report…
      </div>
    );
  }

  if (state.status === "missing") {
    return (
      <div className="space-y-6 rounded-2xl border border-amber-400/30 bg-amber-950/20 p-8">
        <h1 className="text-lg font-semibold text-amber-100">Report not available</h1>
        <p className="text-sm leading-relaxed text-amber-100/90">
          {copy.errors.reportNotFound}
        </p>
        <Link
          href="/"
          className="inline-flex rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500"
        >
          Back to upload
        </Link>
      </div>
    );
  }

  if (state.result.media_type === "audio") {
    return <AudioReport key={runId} result={state.result} audio={state.meta?.audio} />;
  }

  return (
    <>
      {state.imagesMissing ? (
        <div className="mb-6 rounded-xl border border-amber-400/30 bg-amber-950/20 px-4 py-3 text-sm text-amber-100/90">
          {copy.errors.reportImagesMissing}
        </div>
      ) : null}
      <ResultsReport
        result={state.result}
        meta={state.meta}
        previewMismatch={state.previewMismatch}
      />
    </>
  );
}
