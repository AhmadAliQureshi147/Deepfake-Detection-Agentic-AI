"""CrewAI crew assembly.

Wraps the deterministic tool functions in `api.agentic.tools` as
CrewAI `BaseTool` subclasses, then builds the 9-agent crew using the
agents/tasks defined in `agents.py` and `tasks.py`.

Uses hierarchical process with `Crew Manager Agent` as supervisor when
supported; falls back to sequential if the provider rejects the manager
tool-calling chain.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Callable, Dict, Optional

from .agents import build_agents
from .context import InvestigationContext
from .tasks import build_tasks

logger = logging.getLogger(__name__)


def _make_tool_factory(ctx: InvestigationContext) -> Callable[[str, str, Callable[[InvestigationContext], Dict[str, Any]]], object]:
    """Returns a factory that builds CrewAI tools bound to the current ctx."""
    from crewai.tools import BaseTool  # type: ignore
    from pydantic import PrivateAttr

    def _factory(
        tool_name: str,
        tool_description: str,
        fn: Callable[[InvestigationContext], Dict[str, Any]],
    ):
        class _CtxTool(BaseTool):
            name: str = tool_name
            description: str = tool_description
            _ctx: InvestigationContext = PrivateAttr()

            def __init__(self, **data):
                super().__init__(**data)
                self._ctx = ctx

            def _run(self, *args, **kwargs) -> str:
                try:
                    result = fn(self._ctx)
                except Exception as exc:
                    logger.exception("Tool %s raised", tool_name)
                    return json.dumps({"status": "error", "error": str(exc)})
                return json.dumps(_jsonable(result))[:8000]

        return _CtxTool()

    return _factory


def _jsonable(obj: Any) -> Any:
    """Strip non-JSON-serializable values and big base64 blobs so the LLM
    gets clean text it can actually reason about."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {
            str(k): _jsonable(v)
            for k, v in obj.items()
            if k not in ("heatmap_png_base64", "overlay_png_base64", "raw")
        }
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    try:
        return float(obj)
    except Exception:
        return str(obj)


def build_crew(
    ctx: InvestigationContext,
    llm,
    *,
    hierarchical: bool = True,
) -> Optional[object]:
    """Build the CrewAI crew. Returns None if crewai cannot be imported."""
    try:
        from crewai import Crew, Process  # type: ignore
    except Exception:
        logger.exception("crewai not installed; cannot build crew.")
        return None

    factory = _make_tool_factory(ctx)
    agents = build_agents(ctx, llm, factory)
    tasks = build_tasks(agents)

    specialists = [
        agents["local_model"],
        agents["sightengine"],
        agents["metadata"],
        agents["ocr"],
        agents["visual_forensics"],
        agents["image_quality"],
        agents["face_region"],
        agents["evidence_fusion"],
        agents["report_writer"],
    ]

    crew_verbose = os.environ.get("CREWAI_VERBOSE", "true").lower() in (
        "1",
        "true",
        "yes",
    )

    process = Process.hierarchical if hierarchical else Process.sequential
    crew_kwargs: Dict[str, Any] = {
        "agents": specialists,
        "tasks": tasks,
        "process": process,
        "verbose": crew_verbose,
    }
    if hierarchical:
        crew_kwargs["manager_agent"] = agents["crew_manager"]

    crew = Crew(**crew_kwargs)
    logger.info(
        "crew_built process=%s agents=%s verbose=%s",
        "hierarchical" if hierarchical else "sequential",
        len(specialists),
        crew_verbose,
    )
    return crew
