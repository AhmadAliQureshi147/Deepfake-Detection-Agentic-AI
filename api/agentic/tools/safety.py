"""Safety helpers for the agentic investigation.

Centralizes:

- File size and MIME validation (magic bytes when `python-magic` is
  installed, falling back to PIL).
- Filename sanitization for shell-tool subprocess calls.
- Per-tool subprocess timeout wrapper.
- An in-process semaphore that caps the number of concurrently running
  crews per worker (keeps OpenAI bursts and TF memory usage bounded).
"""

from __future__ import annotations

import logging
import re
import subprocess
import threading
from typing import Iterable, Optional, Tuple

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
ALLOWED_MIME = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class CrewSemaphore:
    """In-process limit on concurrent crew kickoffs.

    OpenAI calls and TensorFlow inference can spike memory and rate
    limits if many uploads land at once. The default of 1 keeps the
    first-pass deterministic; set `AGENTIC_MAX_CONCURRENT_CREWS` to
    raise the cap.
    """

    def __init__(self, limit: int = 1) -> None:
        self._sem = threading.BoundedSemaphore(max(1, int(limit)))

    def __enter__(self):
        self._sem.acquire()
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self._sem.release()
        except ValueError:
            pass


_DEFAULT_LIMIT = 1
_GLOBAL_SEM = CrewSemaphore(_DEFAULT_LIMIT)


def get_crew_semaphore() -> CrewSemaphore:
    return _GLOBAL_SEM


def reconfigure_crew_semaphore(limit: int) -> None:
    global _GLOBAL_SEM
    _GLOBAL_SEM = CrewSemaphore(limit)


def detect_mime(raw: bytes) -> Optional[str]:
    """Best-effort MIME from magic bytes; returns None if undetectable."""
    if not raw:
        return None
    try:
        import magic  # type: ignore

        return magic.from_buffer(raw, mime=True)
    except Exception:
        pass
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return None


def assert_upload_allowed(raw: bytes) -> str:
    """Raises ValueError if the upload is empty, too large, or not a
    recognized image MIME. Returns the detected MIME on success."""
    if not raw:
        raise ValueError("Empty file.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"File too large ({len(raw) / 1024 / 1024:.1f} MB); max {MAX_UPLOAD_BYTES // 1024 // 1024} MB."
        )
    mime = detect_mime(raw)
    if mime is None:
        raise ValueError("Could not determine file type from magic bytes.")
    if mime not in ALLOWED_MIME:
        raise ValueError(f"Unsupported file type '{mime}'. Allowed: {sorted(ALLOWED_MIME)}.")
    return mime


def safe_filename(name: str, fallback: str = "image") -> str:
    """Strip dangerous characters from a filename before passing to shell tools."""
    base = (name or "").rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    cleaned = SAFE_NAME_RE.sub("_", base).strip("._")
    return cleaned or fallback


def run_with_timeout(
    cmd: Iterable[str],
    timeout: int,
    *,
    check: bool = False,
) -> Tuple[int, str, str]:
    """Run a subprocess with a hard wall-clock timeout. Always returns
    (returncode, stdout, stderr); never raises CalledProcessError."""
    cmd_list = list(cmd)
    try:
        proc = subprocess.run(
            cmd_list,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=check,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired:
        logger.warning("Command timed out after %ss: %s", timeout, " ".join(cmd_list[:3]))
        return 124, "", "timeout"
    except FileNotFoundError:
        return 127, "", "binary not found"
    except Exception as exc:
        logger.exception("Subprocess failed: %s", " ".join(cmd_list[:3]))
        return 1, "", str(exc)
