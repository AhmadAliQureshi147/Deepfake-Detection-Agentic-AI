"""Rank supplied evidence with the Grok Build dashboard key.

The key is a Cursor agent credential. It is not an xAI chat key, so it is
sent only to the local Cursor bridge. The agent is given no tools and an
empty working folder, so it cannot read or edit this project.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from tempfile import TemporaryDirectory

logger = logging.getLogger(__name__)
_PATCHED = False


def _windows_bridge_fix():
    """Windows select() cannot wait on the bridge stderr pipe."""
    global _PATCHED
    if _PATCHED or sys.platform != "win32":
        _PATCHED = True
        return
    import cursor_sdk._bridge as bridge

    original = bridge._read_discovery

    def _read_discovery(process, timeout, lines=None):
        try:
            return original(process, timeout, lines)
        except OSError as exc:
            if getattr(exc, "winerror", None) != 10038:
                raise
        if process.stderr is None:
            raise
        buffered = lines if lines is not None else bridge.StderrLines()
        stderr_fd = process.stderr.fileno()
        os.set_blocking(stderr_fd, False)
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                while True:
                    try:
                        chunk = os.read(stderr_fd, 8192)
                    except BlockingIOError:
                        break
                    if not chunk:
                        last = buffered.finish()
                        found = bridge.parse_discovery_line(last) if last else None
                        if found is not None:
                            return found
                        break
                    buffered.feed(chunk)
                    while (line := buffered.pop_line()) is not None:
                        found = bridge.parse_discovery_line(line)
                        if found is not None:
                            return found
                if process.poll() is not None:
                    raise bridge.CursorSDKError("Bridge exited before discovery")
                time.sleep(0.05)
            raise bridge.CursorSDKError("Timed out waiting for bridge discovery")
        finally:
            os.set_blocking(stderr_fd, True)

    bridge._read_discovery = _read_discovery
    _PATCHED = True


def parse_order(text, choices):
    """Return the choice IDs only when the reply is a permutation of them."""
    if not text:
        return None
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return None
    try:
        order = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if isinstance(order, list) and sorted(order) == sorted(choices):
        return order
    return None


def rank(instruction, context, choices):
    """Ask Grok Build to order choice IDs. Returns None when the key cannot be used."""
    key = (os.getenv("CURSOR_API_KEY") or "").strip()
    if not key or not choices:
        return None
    _windows_bridge_fix()
    try:
        from cursor_sdk import Agent, AgentOptions, LocalAgentOptions
    except Exception:
        logger.warning("Grok Build SDK is not installed.")
        return None
    model = (os.getenv("CURSOR_MODEL") or "composer-2.5").strip()
    prompt = (
        "Reorder the choice IDs. Use only the supplied evidence. "
        "Return a JSON array of every choice ID, with nothing before or after it.\n"
        + instruction
        + "\nEvidence:\n"
        + json.dumps(context)
        + "\nChoices: "
        + json.dumps(choices)
    )
    try:
        with TemporaryDirectory(prefix="guard-rank-") as folder:
            result = Agent.prompt(
                prompt,
                AgentOptions(
                    api_key=key,
                    model=model,
                    tools=[],
                    local=LocalAgentOptions(
                        cwd=folder,
                        setting_sources=[],
                    ),
                ),
            )
    except Exception as exc:
        code = getattr(exc, "code", None)
        status = getattr(exc, "status", None)
        logger.warning("Grok Build ranking unavailable (%s %s).", code, status)
        if not isinstance(exc, Exception):
            raise
        return None
    if getattr(result, "status", "") not in ("finished", "completed", "success"):
        # RunResultStatus values vary by SDK version. A non-empty result is enough.
        if not getattr(result, "result", ""):
            logger.warning("Grok Build ranking status: %s", getattr(result, "status", ""))
            return None
    return parse_order(getattr(result, "result", "") or "", choices)
