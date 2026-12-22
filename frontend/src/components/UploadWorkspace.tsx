"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { MediaResponse } from "@/lib/analysisTypes";
import { apiBase } from "@/lib/apiBase";
import { copy } from "@/lib/copy";
import {
  beginAnalysisSession,
  fileToStoredMeta,
  openResultsPage,
  saveAnalysisSession,
} from "@/lib/sessionAnalysis";

const PROGRESS_STEPS = [
  "Sending image to the analysis service…",
  "Local Model Agent + forensic agents (metadata, OCR, noise/sharpness, quality)…",
  "Crew Manager Agent orchestrating specialists (Grok)…",
  "Evidence Fusion Agent + building your report…",
] as const;

const PROGRESS_STEPS_NO_LLM = [
  "Sending image to the analysis service…",
  "Local Model Agent + forensic agents (metadata, OCR, noise/sharpness, quality)…",
  "Evidence Fusion Agent + building your report…",
] as const;

const AUDIO_EXTENSIONS = [".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".webm"];
function isAudioFile(file: File) {
  return AUDIO_EXTENSIONS.some(ext => file.name.toLowerCase().endsWith(ext));
}
const AUDIO_STEPS = ["Sending audio to the analysis service…", "Waiting for audio evidence and the final report…"];
const ANALYZE_ENDPOINT = "/api/analyze";
const STEP_INTERVAL_MS = 45_000;
const HEARTBEAT_INTERVAL_MS = 25_000;

function nowStamp(): string {
  return new Date().toLocaleTimeString(undefined, {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  });
}

function formatElapsed(ms: number): string {
  const total = Math.floor(ms / 1000);
  const m = Math.floor(total / 60);
  const s = total % 60;
  return m > 0 ? `${m}m ${s}s` : `${s}s`;
}

export function UploadWorkspace() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [logLines, setLogLines] = useState<string[]>([]);
  const [elapsedMs, setElapsedMs] = useState(0);
  const stepTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const heartbeatTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const stepIndexRef = useRef(0);
  const startedAtRef = useRef(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const isAudio = !!file && isAudioFile(file);
  const [checking, setChecking] = useState(false);
  const [brain, setBrain] = useState<"none" | "grok">("none");

  const appendLog = useCallback((line: string) => {
    setLogLines((prev) => [...prev, `[${nowStamp()}] ${line}`]);
  }, []);

  const clearTimers = useCallback(() => {
    if (stepTimerRef.current) {
      clearInterval(stepTimerRef.current);
      stepTimerRef.current = null;
    }
    if (heartbeatTimerRef.current) {
      clearInterval(heartbeatTimerRef.current);
      heartbeatTimerRef.current = null;
    }
  }, []);

  useEffect(() => clearTimers, [clearTimers]);

  useEffect(() => {
    if (!loading) {
      setElapsedMs(0);
      return;
    }
    const tick = setInterval(() => {
      if (startedAtRef.current > 0) {
        setElapsedMs(Date.now() - startedAtRef.current);
      }
    }, 500);
    return () => clearInterval(tick);
  }, [loading]);

  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  function onPick(f: File | null) {
    const audio = !!f && isAudioFile(f);
    let message = null;
    if (f && ((!audio && !/\.(jpe?g|png)$/i.test(f.name)) ||
      (f.type.startsWith("video/") && !/\.webm$/i.test(f.name)))) {
      message = "Choose a supported image or audio file. Video is not supported.";
    } else if (f && audio && f.size > 15 * 1024 * 1024) {
      message = "Audio must be 15 MiB or smaller.";
    }
    if (message) f = null;
    if (!f && inputRef.current) inputRef.current.value = "";
    setChecking(!!f && audio);
    setLogLines([]);
    setFile(f);
    setPreviewUrl(f ? URL.createObjectURL(f) : null);
    setError(message);
  }

  useEffect(() => {
    if (!previewUrl || !isAudio) return;
    // Browsers often identify audio-only WebM as video/webm. Check for a visual track.
    const probe = document.createElement("video");
    probe.preload = "metadata";
    const done = () => setChecking(false);
    probe.onloadedmetadata = () => {
      if (probe.videoWidth || probe.videoHeight || (Number.isFinite(probe.duration) && probe.duration > 300)) {
        onPick(null);
        setError(probe.videoWidth || probe.videoHeight ? "Video is not supported." : "Audio must be 5 minutes or shorter.");
      }
      done();
    };
    // Unsupported codecs and unknown durations are validated by the server.
    probe.onerror = done;
    probe.src = previewUrl;
    const timeout = setTimeout(done, 4000);
    return () => {
      clearTimeout(timeout);
      probe.onloadedmetadata = probe.onerror = null;
      probe.removeAttribute("src");
    };
  }, [previewUrl, isAudio]);

  const analyze = useCallback(async () => {
    if (!file) {
      setError(copy.errors.needFile);
      return;
    }
    setLoading(true);
    setError(null);
    setLogLines([]);
    setElapsedMs(0);
    clearTimers();

    const runId = beginAnalysisSession();
    const steps = isAudio ? AUDIO_STEPS : brain === "none" ? PROGRESS_STEPS_NO_LLM : PROGRESS_STEPS;
    startedAtRef.current = Date.now();
    stepIndexRef.current = 0;
    appendLog(steps[0]);

    stepTimerRef.current = setInterval(() => {
      if (stepIndexRef.current < steps.length - 1) {
        stepIndexRef.current += 1;
        appendLog(steps[stepIndexRef.current]!);
      }
    }, STEP_INTERVAL_MS);

    heartbeatTimerRef.current = setInterval(() => {
      appendLog(
        `Still analyzing… ${formatElapsed(Date.now() - startedAtRef.current)} elapsed`,
      );
    }, HEARTBEAT_INTERVAL_MS);

    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("llm_brain", brain);
      const url = `${apiBase()}${ANALYZE_ENDPOINT}`;
      const res = await fetch(url, { method: "POST", body: fd });
      if (!res.ok) {
        const body = await res.json().catch(() => null);
        const message = typeof body?.detail === "string" ? body.detail : `Analysis failed (${res.status} ${res.statusText}).`;
        setError(message);
        appendLog(message);
        return;
      }
      const data = (await res.json()) as MediaResponse;
      clearTimers();
      appendLog(
        `Analysis finished in ${formatElapsed(Date.now() - startedAtRef.current)}.`,
      );

      const meta = data.media_type === "audio" ? { fileName: file.name, audio: file } : await fileToStoredMeta(file);
      const saved = await saveAnalysisSession(runId, data, meta);
      if (!saved.resultStored) {
        throw new Error(`__storage__:${copy.errors.sessionStoreFailed}`);
      }
      if (!saved.metaStored) {
        appendLog(
          "Note: lightweight browser cache skipped; full report is stored for this tab.",
        );
      }

      appendLog("Opening report…");
      openResultsPage(runId);
    } catch (e: unknown) {
      clearTimers();
      const tried = `${apiBase()}${ANALYZE_ENDPOINT}`;
      const detail = e instanceof Error ? e.message : String(e);
      const storageFailed = detail.startsWith("__storage__:");
      const elapsedMs = Date.now() - startedAtRef.current;
      const midRun =
        !storageFailed &&
        /failed to fetch|networkerror|load failed/i.test(detail) &&
        elapsedMs > 30_000;
      const message = storageFailed
        ? detail.replace(/^__storage__:/, "")
        : midRun
          ? `${copy.errors.connectionMidRun}\n\nRequest URL: ${tried}\n${detail}`
          : `${copy.errors.connection}\n\nRequest URL: ${tried}\n${detail}`;
      setError(message);
      appendLog(
        storageFailed
          ? `Analysis finished but report could not be opened (${message.slice(0, 80)}…).`
          : `Request failed (${detail}). See message above.`,
      );
    } finally {
      clearTimers();
      setLoading(false);
    }
  }, [appendLog, brain, clearTimers, file, isAudio]);

  return (
    <div className="relative flex flex-col gap-10">
      <div
        aria-hidden
        className="pointer-events-none absolute inset-0 -z-10 overflow-hidden rounded-none opacity-90"
      >
        <div className="absolute -left-1/4 top-0 h-[420px] w-[70%] rounded-full bg-indigo-600/20 blur-[100px]" />
        <div className="absolute -right-1/4 bottom-0 h-[380px] w-[60%] rounded-full bg-violet-600/15 blur-[90px]" />
      </div>

      <header className="flex flex-col gap-5 border-b border-white/10 pb-10">
        <span className="inline-flex w-fit items-center rounded-full border border-white/10 bg-white/5 px-3 py-1 text-xs font-medium uppercase tracking-widest text-indigo-200/90">
          Analysis workspace
        </span>
        <div className="space-y-3">
          <h1 className="bg-gradient-to-br from-white via-slate-100 to-slate-400 bg-clip-text text-3xl font-bold tracking-tight text-transparent md:text-4xl md:leading-tight">
            {copy.meta.title}
          </h1>
          <p className="max-w-2xl text-base leading-relaxed text-slate-400">
            {copy.meta.subtitle}
          </p>
        </div>
      </header>

      <section className="space-y-6">
        <div className="space-y-5 rounded-2xl border border-white/10 bg-slate-900/50 p-6 shadow-2xl shadow-indigo-950/40 ring-1 ring-white/5 backdrop-blur-sm md:p-8">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
            <span className="h-2 w-2 rounded-full bg-indigo-400 shadow-[0_0_8px_rgba(129,140,248,0.8)]" />
            {copy.upload.label}
          </div>
          <label className="sr-only" htmlFor="file-input">
            {copy.upload.label}
          </label>
          <input
            id="file-input"
            type="file"
            ref={inputRef}
            accept={["image/jpeg", "image/png", ...AUDIO_EXTENSIONS].join(",")}
            disabled={loading}
            onChange={(e) => onPick(e.target.files?.[0] ?? null)}
            className="block w-full rounded-xl border border-dashed border-white/15 bg-slate-950/50 px-4 py-8 text-sm text-slate-300 file:mr-4 file:rounded-lg file:border-0 file:bg-indigo-600 file:px-4 file:py-2.5 file:text-sm file:font-semibold file:text-white file:shadow-lg file:transition hover:file:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
          />
          <p className="text-xs leading-relaxed text-slate-400">
            {copy.upload.hint}
          </p>
          <div className="flex flex-col gap-2">
            <label htmlFor="llm-brain" className="text-sm font-semibold text-slate-200">
              {copy.upload.brainLabel}
            </label>
            <select
              id="llm-brain"
              value={brain}
              disabled={loading}
              onChange={(e) => setBrain(e.target.value === "grok" ? "grok" : "none")}
              className="w-full max-w-xs rounded-xl border border-white/15 bg-slate-950/70 px-3 py-2.5 text-sm text-slate-100 outline-none ring-indigo-500/40 focus:ring-2 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <option value="none">{copy.upload.brainNone}</option>
              <option value="grok">{copy.upload.brainGrok}</option>
            </select>
            <p className="text-xs leading-relaxed text-slate-400">
              {brain === "none" ? copy.upload.brainNoneHint : copy.upload.brainGrokHint}
            </p>
          </div>
          <p className="rounded-xl border border-indigo-400/20 bg-indigo-500/10 p-3 text-sm text-indigo-100">
            {brain === "none"
              ? "Audio may be sent to a configured external detection service. The language model is not used. The recording is stored in this browser for playback."
              : "Audio may be sent to a configured external detection service, and derived metrics may be sent to a language model (LLM). The recording is stored in this browser for playback."}
          </p>
          {previewUrl && isAudio && (
            <audio key={previewUrl} controls preload="metadata" src={previewUrl} className="w-full" />
          )}

          <div className="flex flex-wrap gap-3 pt-1">
            <button
              type="button"
              onClick={() => void analyze()}
              disabled={loading || checking}
              className="rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-900/40 transition hover:from-indigo-500 hover:to-violet-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? copy.upload.busy : copy.upload.analyze}
            </button>
            <button
              type="button"
              disabled={loading}
              onClick={() => onPick(null)}
              className="rounded-xl border border-white/15 bg-white/5 px-5 py-2.5 text-sm font-medium text-slate-200 transition hover:bg-white/10 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {copy.upload.clear}
            </button>
          </div>

          {previewUrl && !isAudio ? (
            <div className="relative overflow-hidden rounded-xl border border-white/10 bg-slate-950/40 ring-1 ring-white/5">
              <img
                src={previewUrl}
                alt=""
                className={`max-h-72 w-full object-contain transition ${loading ? "opacity-40 blur-[1px]" : ""}`}
              />
              {loading ? (
                <div
                  className="absolute inset-0 flex flex-col items-center justify-center gap-4 bg-slate-950/75 px-6 py-8 backdrop-blur-sm"
                  role="status"
                  aria-live="polite"
                  aria-busy="true"
                >
                  <div
                    className="h-12 w-12 animate-spin rounded-full border-[3px] border-indigo-400/30 border-t-indigo-400"
                    aria-hidden
                  />
                  <div className="max-w-sm space-y-2 text-center">
                    <p className="text-sm font-semibold text-white">
                      {copy.upload.processingTitle}
                    </p>
                    <p className="text-xs leading-relaxed text-slate-300">
                      {copy.upload.processingSubtitle}
                    </p>
                    <p className="font-mono text-xs text-indigo-200/90">
                      {formatElapsed(elapsedMs)} elapsed
                    </p>
                    <p className="text-[11px] leading-relaxed text-slate-500">
                      {copy.upload.processingWhySlow}
                    </p>
                  </div>
                </div>
              ) : null}
            </div>
          ) : loading ? (
            <div
              className="flex flex-col items-center justify-center gap-4 rounded-xl border border-white/10 bg-slate-950/40 px-6 py-14 ring-1 ring-white/5"
              role="status"
              aria-live="polite"
              aria-busy="true"
            >
              <div
                className="h-12 w-12 animate-spin rounded-full border-[3px] border-indigo-400/30 border-t-indigo-400"
                aria-hidden
              />
              <p className="text-sm font-semibold text-white">
                Processing your audio
              </p>
              <p className="font-mono text-xs text-indigo-200/90">
                {formatElapsed(elapsedMs)} elapsed
              </p>
            </div>
          ) : null}

          <div className="border-t border-white/10 pt-5">
            <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-sm font-semibold text-slate-200">
                {copy.upload.logTitle}
              </h2>
              <p className="text-[11px] text-slate-500">{copy.upload.logHint}</p>
            </div>
            <div
              className="max-h-52 overflow-y-auto rounded-lg border border-white/5 bg-slate-950/60 px-3 py-2 font-mono text-[11px] leading-relaxed text-slate-400"
              aria-live="polite"
            >
              {logLines.length === 0 ? (
                <span className="text-slate-600">
                  Status lines appear here when you run Analyze.
                </span>
              ) : (
                logLines.map((line, i) => (
                  <div key={`${i}-${line.slice(0, 24)}`}>{line}</div>
                ))
              )}
            </div>
          </div>
        </div>

        {error ? (
          <p className="whitespace-pre-wrap rounded-xl border border-rose-500/30 bg-rose-950/30 px-4 py-3 text-left text-sm leading-relaxed text-rose-200">
            {error}
          </p>
        ) : null}
      </section>
    </div>
  );
}
