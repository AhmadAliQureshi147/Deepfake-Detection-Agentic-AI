import type { AgentReportApi } from "./explainNarrative";
import type { AudioResponse } from "./analysisTypes";

export type PlainAgent = {
  id: string;
  title: string;
  result: string;
  details: string[];
};

export function timestamp(ms: number) {
  const minutes = Math.floor(ms / 60000);
  const seconds = ((ms % 60000) / 1000).toFixed(3).padStart(6, "0");
  return `${minutes}:${seconds}`;
}

export function segmentLabel(segment: AudioResponse["segments"][number]) {
  const score = segment.score == null ? "" : ` · Score ${segment.score}`;
  return `${timestamp(segment.start_ms)} – ${timestamp(segment.end_ms)} · ${segment.verdict}${score}`;
}

export function audioWarnings(result: AudioResponse) {
  return [
    ...(result.needs_human_review ? ["Human review recommended."] : []),
    ...result.contradictions,
  ];
}

export const audioCaution =
  "Reported classification for this recording. Speaker identity is not determined.";

export function productSummary(result: AudioResponse): string {
  const index = result.summary.match(/index (\d+\.\d+)/)?.[1];
  const indexText = index ? ` Reported index ${index} (0 real speech, 1 fake speech).` : "";
  if (result.verdict === "Inconclusive speech type") {
    return `The recording does not support a single classification.${indexText}`;
  }
  return `The recording is reported as ${result.verdict}.${indexText}`;
}

function num(agent: AgentReportApi, key: string): number | null {
  const value = agent.evidence?.[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function shown(agent: AgentReportApi, key: string): string | null {
  const value = agent.evidence?.[key];
  if (typeof value === "string" && value.trim()) return value;
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  return null;
}

function spokenTimes(findings: string[]): string[] {
  return findings
    .filter((line) => /confidence/i.test(line) && /\d/.test(line))
    .map((line) =>
      line
        .replace(/:\s*marked fake speech/i, ": fake speech")
        .replace(/:\s*synthetic flag/i, ": fake speech")
        .replace(/\s*\(provider confidence\)/i, "")
        .replace("provider confidence", "confidence"),
    );
}

export function plainAgents(result: AudioResponse): PlainAgent[] {
  return result.agents
    .map((agent) => explainAgent(agent, result))
    .filter((agent): agent is PlainAgent => agent != null);
}

function explainAgent(agent: AgentReportApi, result: AudioResponse): PlainAgent | null {
  const id = agent.id;
  if (agent.status === "error") {
    return {
      id,
      title: agent.name.replace(/ Agent$/, ""),
      result: agent.error || agent.summary || "This part could not finish.",
      details: [],
    };
  }
  if (agent.status === "skipped") {
    return {
      id,
      title: agent.name.replace(/ Agent$/, ""),
      result: agent.summary || "This part was not run.",
      details: [],
    };
  }

  if (id === "manager" || id === "reasoning") return null;
  if (id === "local") {
    const fake = num(agent, "synthetic_score");
    const heardFake = /fake speech/i.test(agent.summary);
    return {
      id,
      title: "Speech index",
      result: /no usable/i.test(agent.summary)
        ? "No usable speech was available for a speech index."
        : heardFake
          ? "The usable speech is consistent with fake speech."
          : "The usable speech is consistent with real speech.",
      details: fake == null ? [] : [`Index ${fake.toFixed(2)} of 1. A value closer to 1 is more consistent with fake speech.`],
    };
  }
  if (id === "cloud") {
    const times = spokenTimes(agent.findings);
    const heardFake = /fake speech/i.test(agent.summary);
    return {
      id,
      title: "Interval confidence",
      result: /no usable/i.test(agent.summary)
        ? "No usable speech interval was available."
        : heardFake
          ? "Each usable interval is reported as fake speech."
          : "The usable intervals are not reported as fake speech.",
      details: times,
    };
  }
  if (id === "metadata") {
    const seconds = (result.duration_ms / 1000).toFixed(1);
    const rate = shown(agent, "sample_rate") ?? "unknown";
    const channelCount = shown(agent, "channels");
    const channels = channelCount === "1" ? "one channel" : `${channelCount ?? "unknown"} channels`;
    return {
      id,
      title: "Recording",
      result: `${seconds} seconds, ${(shown(agent, "container") ?? "audio").toUpperCase()}, ${channels}, ${rate} Hz.`,
      details: ["Recorded file particulars. They can be altered and are not a classification."],
    };
  }
  if (id === "quality") {
    const active = num(agent, "active_seconds");
    const total = num(agent, "duration_seconds");
    const band = num(agent, "bandwidth_99_hz");
    const contrast = num(agent, "snr_proxy_db");
    const span = active != null && total != null
      ? `About ${active.toFixed(1)} of ${total.toFixed(1)} seconds contain audible sound.`
      : agent.summary;
    return {
      id,
      title: "Signal",
      result: `${span}${band != null ? ` Ninety-nine percent of the energy is at or below ${band} Hz.` : ""}`,
      details: contrast == null ? [] : [`Level contrast ${contrast.toFixed(1)} dB.`],
    };
  }
  if (id === "spectral") {
    const harmonics = num(agent, "mean_supported_harmonics");
    return {
      id,
      title: "Harmonic content",
      result: harmonics == null
        ? "Harmonic content could not be measured."
        : `${harmonics.toFixed(1)} of 5 overtone regions are present above the reporting threshold.`,
      details: [],
    };
  }
  if (id === "temporal") {
    const pauses = num(agent, "pause_count");
    const steps = num(agent, "level_step_count");
    return {
      id,
      title: "Timing",
      result: pauses == null
        ? agent.summary
        : `${pauses} internal pause${pauses === 1 ? "" : "s"} of at least 0.16 seconds. ${steps ?? 0} level changes above 18 dB.`,
      details: [],
    };
  }
  if (id === "prosody") {
    const pitch = num(agent, "pitch_median_hz");
    const range = agent.findings.join(" ").match(/from (\d+) to (\d+)/);
    return {
      id,
      title: "Pitch",
      result: pitch == null
        ? "No stable pitch estimate was obtained."
        : `Median pitch ${Math.round(pitch)} Hz.`,
      details: range ? [`Middle 80% of estimates: ${range[1]}–${range[2]} Hz.`] : [],
    };
  }
  if (id === "segments") {
    const where = agent.findings.filter((line) => /\d/.test(line));
    return {
      id,
      title: "Reported interval",
      result: where.length
        ? `${result.verdict} is reported for ${where.join("; ")}.`
        : "No interval received a fake-speech mark.",
      details: [],
    };
  }
  if (id === "splicing") {
    const hit = agent.findings.find((line) => /near/i.test(line));
    const when = hit?.match(/near ([\d.]+)/)?.[1];
    return {
      id,
      title: "Discontinuity",
      result: when
        ? `A waveform discontinuity is noted near ${when} s. A transient or a join can produce this observation.`
        : "No discontinuity met the reporting threshold.",
      details: [],
    };
  }
  if (id === "fusion") {
    return {
      id,
      title: "Reported classification",
      result: productSummary(result),
      details: [],
    };
  }
  if (id === "writer") {
    return {
      id,
      title: "Scope",
      result: `Classification: ${result.verdict}. Review the reported interval with the original recording. Speaker identity is outside this result.`,
      details: [],
    };
  }
  return {
    id,
    title: agent.name.replace(/ Agent$/, ""),
    result: agent.summary,
    details: agent.findings.filter((line) => line !== agent.summary),
  };
}
