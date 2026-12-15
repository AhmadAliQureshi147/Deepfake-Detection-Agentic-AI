"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import type { AudioResponse } from "@/lib/analysisTypes";
import { audioCaution, audioWarnings, segmentLabel, timestamp } from "@/lib/audioReport";
import { copy } from "@/lib/copy";
import { buildAudioPdfDoc } from "@/lib/pdfReport";
import { clearAnalysisSession } from "@/lib/sessionAnalysis";

const panel = "space-y-3 rounded-2xl border border-white/10 bg-slate-900/60 p-5";
const heading = "text-sm font-bold uppercase tracking-widest text-indigo-200";

function Messages({ items, title }: { items: string[]; title: string }) {
  if (!items.length) return null;
  return (
    <div>
      <h3 className="font-semibold">{title}</h3>
      <ul className="list-disc space-y-1 pl-5">
        {items.map((text, i) => <li key={i}>{text}</li>)}
      </ul>
    </div>
  );
}

export function AudioReport({ result, audio }: { result: AudioResponse; audio?: Blob }) {
  const player = useRef<HTMLAudioElement>(null);
  const [src, setSrc] = useState<string>();
  const [playError, setPlayError] = useState(false);
  useEffect(() => {
    if (!audio) return;
    const url = URL.createObjectURL(audio);
    setSrc(url);
    return () => URL.revokeObjectURL(url);
  }, [audio]);

  function seek(ms: number) {
    const el = player.current;
    if (!el) return;
    el.currentTime = ms / 1000;
    void el.play().catch(() => setPlayError(true));
  }

  const tone = { Genuine: "text-emerald-300", Synthetic: "text-rose-300", Inconclusive: "text-amber-300" };
  return (
    <div className="space-y-6 break-words text-sm leading-relaxed text-slate-300">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 pb-5">
        <h1 className="text-2xl font-bold text-white">GUARD · Audio report</h1>
        <div className="flex flex-wrap gap-3">
          <button className="rounded-lg border border-amber-400/30 bg-amber-500/10 px-4 py-2 font-semibold text-amber-50"
            onClick={() => buildAudioPdfDoc(result).save("guard-audio-report.pdf")}>
            {copy.upload.downloadPdf}
          </button>
          <Link href="/" onClick={clearAnalysisSession} className="rounded-lg bg-indigo-600 px-4 py-2 font-semibold text-white">
            {copy.report.newAnalysis}
          </Link>
        </div>
      </header>
      <section className={panel}>
        <h2 className={heading}>{result.filename} · {timestamp(result.duration_ms)}</h2>
        <p className={`text-3xl font-bold ${tone[result.verdict]}`}>{result.verdict}</p>
        <p>{result.confidence} confidence · Analyzed in {(result.investigation_ms / 1000).toFixed(1)} s</p>
        <p>{result.summary}</p>
        <div className="text-amber-200"><Messages title="Warnings" items={audioWarnings(result)} /></div>
        <p className="text-slate-400">{audioCaution}</p>
        <p className="break-all font-mono text-xs text-slate-400">SHA-256: {result.sha256}</p>
      </section>
      <section className={panel}>
        <h2 className={heading}>Playback &amp; segments</h2>
        {src && <audio ref={player} controls src={src} className="w-full" onError={() => setPlayError(true)} />}
        {!audio && <p className="text-amber-200">Browser storage unavailable. Playback and charts were not saved.</p>}
        {playError && <p role="alert">Playback failed. Try the player controls or a browser that supports this format.</p>}
        <div className="grid max-h-72 gap-2 overflow-y-auto sm:grid-cols-2">
          {result.segments.map((segment, i) => (
            <button key={i} disabled={!src} onClick={() => seek(segment.start_ms)}
              className={`rounded-lg bg-white/5 p-3 text-left text-xs tabular-nums enabled:hover:bg-indigo-500/20 ${tone[segment.verdict]}`}>
              {segmentLabel(segment)}
            </button>
          ))}
        </div>
      </section>
      {Object.entries(result.charts).map(([title, png]) => (
        <figure key={title} className={panel}>
          <figcaption className={heading}>{title}</figcaption>
          <img className="w-full rounded-lg" src={`data:image/png;base64,${png}`} alt={title} />
        </figure>
      ))}
      <h2 className={heading}>Evidence checks ({result.agents.length})</h2>
      <div className="grid gap-4 md:grid-cols-2">
        {result.agents.map(agent => (
          <article key={agent.id} className={panel}>
            <h3 className="text-base font-semibold text-white">{agent.name}</h3>
            <p className="text-xs uppercase tracking-wide text-indigo-200">
              {agent.status}{agent.score != null && ` · Score ${agent.score}`}
            </p>
            <p>{agent.summary}</p>
            <Messages title="Findings" items={agent.findings} />
            <div className="text-amber-200">
              {agent.error && <p>{agent.error}</p>}
              <Messages title="Limitations" items={agent.limitations} />
            </div>
          </article>
        ))}
      </div>
    </div>
  );
}
