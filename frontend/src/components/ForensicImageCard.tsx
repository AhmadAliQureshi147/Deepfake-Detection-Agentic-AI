"use client";

import type { ReactNode } from "react";

export function ForensicImageCard({
  title,
  caption,
  src,
  className = "",
}: {
  title: string;
  caption?: ReactNode;
  src: string;
  className?: string;
}) {
  return (
    <figure
      className={`flex flex-col overflow-hidden rounded-xl border border-white/10 bg-slate-950/50 shadow-lg shadow-indigo-950/20 ring-1 ring-white/5 ${className}`}
    >
      <figcaption className="border-b border-white/5 bg-gradient-to-r from-indigo-950/50 to-slate-950/30 px-3 py-2.5">
        <p className="text-xs font-semibold text-indigo-200/90">{title}</p>
        {caption ? (
          <p className="mt-0.5 text-[10px] leading-snug text-slate-500">{caption}</p>
        ) : null}
      </figcaption>
      <div className="flex min-h-[140px] flex-1 items-center justify-center bg-slate-950/80 p-2">
        <img src={src} alt="" className="max-h-80 w-full object-contain" />
      </div>
    </figure>
  );
}
