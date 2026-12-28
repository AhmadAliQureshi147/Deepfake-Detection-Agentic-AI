"""Run the full Phase 3 audio pass and print progress.

Local scoring uses the RTX 4050. Cloud and Grok calls are retried until they
return a usable result. Only successful rows are written to the workbook.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FULL = HERE / "phase3_full"
LOG_DIR = FULL / "logs"
STATUS = FULL / "phase3_status.txt"
SYSTEM_PY = sys.executable
GROK_PY = ROOT / ".venv" / "Scripts" / "python.exe"


def count_jsonl(path, predicate=None):
    if not path.exists():
        return 0
    total = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            if predicate is None:
                total += 1
            else:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if predicate(row):
                    total += 1
    return total


def gpu_line():
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return output
    except Exception:
        return "GPU status unavailable"


def snapshot():
    features = count_jsonl(FULL / "feature_results.jsonl", lambda row: not row.get("error"))
    cloud = count_jsonl(
        FULL / "cloud_results.jsonl",
        lambda row: row.get("usable") and row.get("http_status") == 200 and row.get("score") is not None,
    )
    grok = count_jsonl(
        FULL / "grok_results.jsonl",
        lambda row: row.get("manager_ok") and row.get("reasoning_ok"),
    )
    return {
        "features": features,
        "cloud": cloud,
        "grok": grok,
        "local": count_jsonl(FULL / "clip_results.jsonl"),
    }


def write_status(note):
    counts = snapshot()
    text = (
        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {note}\n"
        f"GPU {gpu_line()}\n"
        f"local model {counts['local']}/43200\n"
        f"features {counts['features']}/43200\n"
        f"cloud scores {counts['cloud']}\n"
        f"LLM brain rankings {counts['grok']}/43200\n"
    )
    STATUS.write_text(text, encoding="utf-8")
    print(text, flush=True)
    return counts


def start(name, python, script, log_name, extra_env=None):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / log_name
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    handle = log_path.open("a", encoding="utf-8")
    handle.write(f"\n--- start {datetime.now().isoformat()} ---\n")
    handle.flush()
    process = subprocess.Popen(
        [str(python), str(HERE / script)],
        cwd=str(HERE),
        stdout=handle,
        stderr=subprocess.STDOUT,
        env=env,
    )
    print(f"started {name} pid {process.pid} log {log_path}", flush=True)
    return process, handle


def script_running(script_name):
    try:
        output = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select-Object -ExpandProperty CommandLine"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return False
    return script_name in output


def alive(process):
    return process is not None and process.poll() is None


def _cloud_complete():
    rows = []
    path = FULL / "clip_results.jsonl"
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    eligible = {(row["clip_id"], row["level"]) for row in rows}
    saved = set()
    cloud_path = FULL / "cloud_results.jsonl"
    if cloud_path.exists():
        with cloud_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("usable") and row.get("http_status") == 200 and row.get("score") is not None:
                    saved.add((row["clip_id"], row["level"]))
    return eligible <= saved


def main():
    FULL.mkdir(parents=True, exist_ok=True)
    if not GROK_PY.exists():
        raise SystemExit("Grok Python environment is missing.")
    grok_workers = os.getenv("PHASE3_GROK_WORKERS", "24")
    cloud_workers = os.getenv("PHASE3_CLOUD_WORKERS", "3")
    print("Phase 3 full audio run", flush=True)
    print(f"LLM brain workers 1; cloud workers {cloud_workers}", flush=True)
    print(f"status file {STATUS}", flush=True)
    counts = write_status("starting")
    if counts["local"] != 43200:
        raise SystemExit("local Phase 3 scores are incomplete")

    jobs = {}
    handles = []
    scripts = {
        "features": (SYSTEM_PY, "extract_phase3_features.py", "features.log", None),
        "cloud": (SYSTEM_PY, "run_phase3_cloud.py", "cloud.log", {"PHASE3_CLOUD_WORKERS": cloud_workers}),
        "grok": (GROK_PY, "run_phase3_grok.py", "grok.log", {"PHASE3_GROK_WORKERS": grok_workers}),
    }
    for name, (python, script, log_name, extra) in scripts.items():
        if name == "features" and counts["features"] >= 43200:
            jobs[name] = None
            continue
        if script_running(script):
            print(f"{name} is already running", flush=True)
            jobs[name] = None
            continue
        process, handle = start(name, python, script, log_name, extra)
        jobs[name] = process
        handles.append(handle)

    last_middle = time.time()
    restarts = {name: 0 for name in scripts}
    try:
        while True:
            time.sleep(30)
            counts = write_status("running")
            done = {
                "features": counts["features"] >= 43200,
                "cloud": (not script_running("run_phase3_cloud.py")) and jobs["cloud"] is not None and jobs["cloud"].poll() == 0,
                "grok": counts["grok"] >= 43200 and not script_running("run_phase3_grok.py"),
            }
            if jobs["cloud"] is None:
                done["cloud"] = (not script_running("run_phase3_cloud.py")) and counts["cloud"] > 0 and _cloud_complete()
            if jobs["grok"] is not None and jobs["grok"].poll() == 0:
                done["grok"] = counts["grok"] >= 43200
            for name, process in list(jobs.items()):
                if done[name]:
                    continue
                script = scripts[name][1]
                if process is None:
                    if script_running(script):
                        continue
                    if name == "features" and counts["features"] >= 43200:
                        continue
                    if name == "grok" and counts["grok"] >= 43200:
                        continue
                    if name == "cloud" and _cloud_complete():
                        continue
                    restarts[name] += 1
                    if restarts[name] > 30:
                        raise SystemExit(f"{name} stopped and did not recover")
                    print(f"{name} is not running; restarting", flush=True)
                    python, script, log_name, extra = scripts[name]
                    new_process, handle = start(name, python, script, log_name, extra)
                    jobs[name] = new_process
                    handles.append(handle)
                    continue
                if process.poll() is None:
                    continue
                if process.returncode == 0:
                    continue
                restarts[name] += 1
                if restarts[name] > 30:
                    raise SystemExit(f"{name} stopped and did not recover")
                print(f"{name} exited {process.returncode}; restarting", flush=True)
                python, script, log_name, extra = scripts[name]
                new_process, handle = start(name, python, script, log_name, extra)
                jobs[name] = new_process
                handles.append(handle)
            if time.time() - last_middle > 600:
                print("writing middle workbook", flush=True)
                middle = subprocess.run(
                    [SYSTEM_PY, str(HERE / "build_phase3_final.py"), "--middle"],
                    cwd=str(HERE),
                )
                print(f"middle workbook exit {middle.returncode}", flush=True)
                last_middle = time.time()
            if done["features"] and done["cloud"] and done["grok"] and counts["grok"] >= 43200:
                break
    finally:
        for handle in handles:
            handle.close()

    print("building final workbook", flush=True)
    final = subprocess.run([SYSTEM_PY, str(HERE / "build_phase3_final.py")], cwd=str(HERE))
    if final.returncode != 0:
        raise SystemExit("final workbook failed")
    write_status("complete")
    print("Phase 3 run complete", flush=True)


if __name__ == "__main__":
    main()
