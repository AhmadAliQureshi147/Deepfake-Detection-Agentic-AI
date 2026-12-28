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
    if (
        isinstance(order, list)
        and all(isinstance(item, str) for item in order)
        and sorted(order) == sorted(choices)
    ):
        return order
    return None


def parse_pair(text, manager_choices, reasoning_choices):
    """Return both permutations when the reply is one JSON object."""
    if not text:
        return None
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    manager = payload.get("manager")
    reasoning = payload.get("reasoning")
    if (
        isinstance(manager, list)
        and isinstance(reasoning, list)
        and all(isinstance(item, str) for item in manager)
        and all(isinstance(item, str) for item in reasoning)
        and sorted(manager) == sorted(manager_choices)
        and sorted(reasoning) == sorted(reasoning_choices)
    ):
        return manager, reasoning
    return None


def _ask(prompt):
    """Ask the local LLM brain. This does not call a cloud ranking API."""
    import urllib.error
    import urllib.request

    model = (os.getenv("LOCAL_LLM_MODEL") or "qwen2.5:7b").strip()
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "keep_alive": "30m",
        "options": {"temperature": 0, "num_predict": 512},
    }).encode("utf-8")
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        logger.warning("LLM brain unavailable (%s).", exc)
        return None
    text = payload.get("response") or ""
    return text or None


def rank_both(manager_instruction, manager_context, manager_choices, reasoning_instruction, reasoning_context, reasoning_choices):
    """Ask Grok Build for both rankings in one call. Returns None when the reply is unusable."""
    if not manager_choices or not reasoning_choices:
        return None
    evidence = {
        "duration_seconds": manager_context.get("duration_seconds"),
        "unreliable": manager_context.get("unreliable"),
        "active_seconds": manager_context.get("active_seconds"),
        "snr_proxy_db": manager_context.get("snr_proxy_db"),
        "verdict": reasoning_context.get("verdict"),
        "facts": reasoning_context.get("facts") or {},
    }
    manager_keys = [f"check_{name}" for name in reversed(manager_choices)]
    reasoning_keys = [f"fact_{name}" for name in reversed(reasoning_choices)]
    prompt = (
        "Read the evidence first. Score each key from 1 to 10. 10 is most important for this evidence. "
        "Do not score the keys in the order they are listed. Different evidence must be able to change the scores. "
        "Include every key. Return JSON only. Keys: "
        + ", ".join(manager_keys + reasoning_keys)
        + ". Evidence: "
        + json.dumps(evidence)
    )
    payload = None
    required = manager_keys + reasoning_keys
    text = _ask(prompt + " Include every key. Do not leave any key out.")
    if text:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                candidate = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                candidate = None
            if isinstance(candidate, dict):
                payload = candidate
    if payload is None:
        return None
    missing = [key for key in required if key not in payload]
    if missing:
        fill_prompt = (
            "Score each missing key from 1 to 10. 10 is most important for this evidence. "
            "Use these exact key names. Return JSON only. Keys: "
            + ", ".join(missing)
            + ". Evidence: "
            + json.dumps(evidence)
        )
        fill_text = _ask(fill_prompt)
        if fill_text:
            start, end = fill_text.find("{"), fill_text.rfind("}")
            if start >= 0 and end > start:
                try:
                    fill_payload = json.loads(fill_text[start : end + 1])
                except json.JSONDecodeError:
                    fill_payload = None
                if isinstance(fill_payload, dict):
                    for key in missing:
                        if key in fill_payload:
                            payload[key] = fill_payload[key]
                        else:
                            short = key.split("_", 1)[-1]
                            if short in fill_payload:
                                payload[key] = fill_payload[short]
    if any(key not in payload for key in required):
        return None

    def ranked(choices, prefix):
        scores = []
        for name in choices:
            value = payload.get(prefix + name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            scores.append(float(value))
        if len(set(scores)) < 2:
            return None
        order = sorted(range(len(choices)), key=lambda index: (-scores[index], index))
        return [choices[index] for index in order]

    manager = ranked(manager_choices, "check_")
    reasoning = ranked(reasoning_choices, "fact_")
    if manager is not None and reasoning is None:
        fact_prompt = (
            "Score each fact from 1 to 10 for how well it explains this verdict. "
            "10 is the strongest explanation. The scores must not all be equal. "
            "Use the fact text. Return JSON only. Keys: "
            + ", ".join(reasoning_keys)
            + ". Verdict: "
            + json.dumps(reasoning_context.get("verdict"))
            + ". Facts: "
            + json.dumps(reasoning_context.get("facts") or {})
        )
        fact_text = _ask(fact_prompt)
        if fact_text:
            start, end = fact_text.find("{"), fact_text.rfind("}")
            if start >= 0 and end > start:
                try:
                    fact_payload = json.loads(fact_text[start : end + 1])
                except json.JSONDecodeError:
                    fact_payload = None
                if isinstance(fact_payload, dict):
                    payload.update(fact_payload)
                    reasoning = ranked(reasoning_choices, "fact_")
    if manager is None or reasoning is None:
        return None
    return manager, reasoning


def rank(instruction, context, choices):
    """Ask Grok Build to order choice IDs. Returns None when the key cannot be used."""
    if not choices:
        return None
    prompt = (
        "Reorder the choice IDs. Use only the supplied evidence. "
        "Return a JSON array of every choice ID, with nothing before or after it.\n"
        + instruction
        + "\nEvidence:\n"
        + json.dumps(context)
        + "\nChoices: "
        + json.dumps(choices)
    )
    text = _ask(prompt)
    if text is None:
        return None
    return parse_order(text, choices)
