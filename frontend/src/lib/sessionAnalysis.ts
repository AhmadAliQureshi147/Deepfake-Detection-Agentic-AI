import type { MediaResponse } from "@/lib/analysisTypes";

const KEY_ACTIVE_RUN = "ida_analysis_v2_active_run";
const KEY_META_PREFIX = "ida_analysis_v2_meta_";
const KEY_SLIM_RESULT_PREFIX = "ida_analysis_v2_slim_";
const IDB_NAME = "ida_analysis_v1";
const IDB_STORE = "runs";
const IDB_VERSION = 1;
const GLOBAL_MEMORY_KEY = "__ida_analysis_memory_runs__";

export type StoredAnalysisMeta = {
  fileName: string;
  audio?: Blob;
  previewBase64?: string;
  previewMime?: "JPEG" | "PNG";
  imageSha256?: string;
  runId?: string;
  analyzedAt?: string;
};

type RunRecord = {
  result: MediaResponse;
  meta: StoredAnalysisMeta;
};

function memoryRuns(): Map<string, RunRecord> {
  const g = globalThis as typeof globalThis & {
    [GLOBAL_MEMORY_KEY]?: Map<string, RunRecord>;
  };
  if (!g[GLOBAL_MEMORY_KEY]) {
    g[GLOBAL_MEMORY_KEY] = new Map();
  }
  return g[GLOBAL_MEMORY_KEY];
}

function metaKey(runId: string): string {
  return `${KEY_META_PREFIX}${runId}`;
}

function slimResultKey(runId: string): string {
  return `${KEY_SLIM_RESULT_PREFIX}${runId}`;
}

function slimMeta(meta: StoredAnalysisMeta): StoredAnalysisMeta {
  return {
    fileName: meta.fileName,
    runId: meta.runId,
    imageSha256: meta.imageSha256,
    analyzedAt: meta.analyzedAt,
  };
}

/** Remove large base64 blobs so sessionStorage can hold scores/agents if IndexedDB fails. */
function stripHeavyPayload<T>(value: T): T {
  if (Array.isArray(value)) {
    return value.map((item) => stripHeavyPayload(item)) as T;
  }
  if (value && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [key, child] of Object.entries(value as Record<string, unknown>)) {
      if (key.includes("base64")) {
        out[key] = null;
      } else {
        out[key] = stripHeavyPayload(child);
      }
    }
    return out as T;
  }
  return value;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB unavailable"));
      return;
    }
    const req = indexedDB.open(IDB_NAME, IDB_VERSION);
    req.onerror = () => reject(req.error ?? new Error("IndexedDB open failed"));
    req.onsuccess = () => resolve(req.result);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
  });
}

async function idbPut(runId: string, record: RunRecord): Promise<void> {
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(IDB_STORE, "readwrite");
    tx.oncomplete = () => resolve();
    tx.onabort = () => reject(tx.error ?? new Error("IndexedDB write aborted"));
    tx.onerror = () => reject(tx.error ?? new Error("IndexedDB transaction failed"));
    tx.objectStore(IDB_STORE).put(record, runId);
  });
  db.close();
}

async function idbGet(runId: string): Promise<RunRecord | null> {
  const db = await openDb();
  const record = await new Promise<RunRecord | null>((resolve, reject) => {
    const tx = db.transaction(IDB_STORE, "readonly");
    tx.onerror = () => reject(tx.error ?? new Error("IndexedDB read failed"));
    const req = tx.objectStore(IDB_STORE).get(runId);
    req.onsuccess = () => resolve((req.result as RunRecord | undefined) ?? null);
    req.onerror = () => reject(req.error ?? new Error("IndexedDB get failed"));
  });
  db.close();
  return record;
}

async function idbClearAll(): Promise<void> {
  if (typeof indexedDB === "undefined") return;
  try {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error("IndexedDB clear failed"));
      tx.objectStore(IDB_STORE).clear();
    });
    db.close();
  } catch {
    /* ignore */
  }
}

function tryLoadSessionStorageSlim(runId: string): RunRecord | null {
  try {
    const raw = sessionStorage.getItem(slimResultKey(runId));
    if (!raw) return null;
    const result = JSON.parse(raw) as MediaResponse;
    const metaRaw = sessionStorage.getItem(metaKey(runId));
    const meta = metaRaw
      ? (JSON.parse(metaRaw) as StoredAnalysisMeta)
      : { fileName: "image", runId };
    return { result, meta };
  } catch {
    return null;
  }
}

async function tryLoadFromIdb(runId: string): Promise<RunRecord | null> {
  try {
    return await idbGet(runId);
  } catch {
    return null;
  }
}

/** Clear previous report data before starting a new analysis. */
export function beginAnalysisSession(): string {
  clearAnalysisSession();
  const runId = `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
  try {
    sessionStorage.setItem(KEY_ACTIVE_RUN, runId);
  } catch {
    /* ignore */
  }
  return runId;
}

export async function saveAnalysisSession(
  runId: string,
  result: MediaResponse,
  meta: StoredAnalysisMeta,
): Promise<{
  ok: boolean;
  resultStored: boolean;
  metaStored: boolean;
  idbStored: boolean;
}> {
  const payload: StoredAnalysisMeta = {
    ...meta,
    runId,
    imageSha256: result.media_type === "audio" ? undefined : result.image_sha256 ?? meta.imageSha256,
    analyzedAt: new Date().toISOString(),
  };
  const record: RunRecord = { result, meta: payload };

  memoryRuns().set(runId, record);

  let idbStored = false;
  try {
    await idbPut(runId, record);
    idbStored = true;
  } catch {
    idbStored = false;
  }

  let slimStored = false;
  if (!idbStored) {
    try {
      sessionStorage.setItem(
        slimResultKey(runId),
        JSON.stringify(stripHeavyPayload(result.media_type === "audio" ? { ...result, charts: {} } : result)),
      );
      slimStored = true;
    } catch {
      slimStored = false;
    }
  }

  let metaStored = false;
  try {
    sessionStorage.setItem(KEY_ACTIVE_RUN, runId);
    sessionStorage.setItem(metaKey(runId), JSON.stringify(slimMeta(payload)));
    metaStored = true;
  } catch {
    metaStored = false;
  }

  // Full navigation discards the in-memory cache.
  const resultStored = idbStored || slimStored;
  return {
    ok: resultStored && (metaStored || idbStored || slimStored),
    resultStored,
    metaStored,
    idbStored,
  };
}

export async function loadAnalysisSession(
  runId?: string | null,
  options?: { retries?: number; delayMs?: number },
): Promise<{
  result: MediaResponse | null;
  meta: StoredAnalysisMeta | null;
  mismatch: boolean;
  imagesMissing: boolean;
}> {
  if (typeof window === "undefined") {
    return { result: null, meta: null, mismatch: false, imagesMissing: false };
  }

  const active =
    runId?.trim() || sessionStorage.getItem(KEY_ACTIVE_RUN) || "";
  if (!active) {
    return { result: null, meta: null, mismatch: false, imagesMissing: false };
  }

  const retries = options?.retries ?? 10;
  const delayMs = options?.delayMs ?? 200;

  let record: RunRecord | null = memoryRuns().get(active) ?? null;
  let imagesMissing = false;

  if (!record) {
    for (let i = 0; i < retries; i += 1) {
      record = await tryLoadFromIdb(active);
      if (record) {
        memoryRuns().set(active, record);
        break;
      }
      await sleep(delayMs);
    }
  }

  if (!record) {
    record = tryLoadSessionStorageSlim(active);
    if (record) {
      memoryRuns().set(active, record);
      imagesMissing = true;
    }
  }

  if (!record) {
    return { result: null, meta: null, mismatch: false, imagesMissing: false };
  }

  const { result, meta } = record;
  const mismatch = !sessionMatchesResult(meta, result);

  return { result, meta, mismatch, imagesMissing };
}

export function clearAnalysisSession(): void {
  memoryRuns().clear();
  void idbClearAll();

  if (typeof window === "undefined") return;
  try {
    const keysToRemove: string[] = [];
    for (let i = 0; i < sessionStorage.length; i++) {
      const k = sessionStorage.key(i);
      if (
        k &&
        (k.startsWith("ida_analysis_v2_result_") ||
          k.startsWith(KEY_SLIM_RESULT_PREFIX) ||
          k.startsWith(KEY_META_PREFIX) ||
          k === KEY_ACTIVE_RUN ||
          k === "ida_analysis_v1_result" ||
          k === "ida_analysis_v1_meta")
      ) {
        keysToRemove.push(k);
      }
    }
    for (const k of keysToRemove) {
      sessionStorage.removeItem(k);
    }
  } catch {
    /* ignore */
  }
}

/** Read file as data URL and extract raw base64 for session storage / PDF. */
export function fileToStoredMeta(file: File): Promise<StoredAnalysisMeta> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = reader.result as string;
      const match = /^data:[^;]+;base64,(.+)$/.exec(dataUrl);
      const previewMime: "JPEG" | "PNG" =
        file.type === "image/png" ? "PNG" : "JPEG";
      resolve({
        fileName: file.name,
        previewBase64: match?.[1],
        previewMime,
      });
    };
    reader.onerror = () => reject(new Error("Failed to read file"));
    reader.readAsDataURL(file);
  });
}

export function sessionMatchesResult(
  meta: StoredAnalysisMeta | null,
  result: MediaResponse,
): boolean {
  if (result.media_type === "audio") return true;
  if (!meta?.imageSha256 || !result.image_sha256) return true;
  return meta.imageSha256.toLowerCase() === result.image_sha256.toLowerCase();
}

/** Full navigation so dev hot-reload does not cancel client-side routing. */
export function openResultsPage(runId: string): void {
  const url = `/results?run=${encodeURIComponent(runId)}`;
  window.location.assign(url);
}
