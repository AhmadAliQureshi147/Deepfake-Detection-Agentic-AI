"""CrewAI agent definitions for the agentic deepfake investigation.

The agent roster matches section 2 of the implementation plan: a Crew
Manager (used as `manager_agent` in the hierarchical process), six
specialist evidence agents, an Evidence Fusion agent, and a Report
Writer agent. Every backstory carries the same guardrail clause so the
LLM cannot fabricate forensic claims.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from .context import InvestigationContext

logger = logging.getLogger(__name__)


GUARDRAIL = (
    "Adopt the tone of a senior image-forensics analyst with 20 years of casework experience: precise, cautious, and evidence-led. "
    "GUARDRAIL: You may only state facts that are present in tool output JSON. "
    "Never invent metrics, scores, model names, or forensic claims. "
    "If a tool returns status=skipped or error, report that plainly."
)


def build_agents(ctx: InvestigationContext, llm, tool_factory) -> Dict[str, Any]:
    """Construct all 9 CrewAI Agent objects.

    `tool_factory` is a callable `(name, description, fn) -> BaseTool`
    that captures the per-request `ctx`. Provided by `crew.py` so this
    module does not import crewai unless an agent is being built.
    """
    from crewai import Agent  # type: ignore

    from .tools import (
        run_face_region,
        run_image_quality,
        run_local_model,
        run_metadata,
        run_ocr_string,
        run_sightengine,
        run_visual_forensics,
    )

    common = {"llm": llm, "verbose": False}

    local_tool = tool_factory(
        "run_local_model",
        "Runs the local EfficientNetB7+attention deepfake detector and Grad-CAM. Returns label, prob_fake, prob_real, and a localization heatmap.",
        run_local_model,
    )
    sightengine_tool = tool_factory(
        "run_sightengine",
        "Calls the Sightengine API for AI-image (genai), deepfake (face manipulation), and image-quality scores.",
        run_sightengine,
    )
    metadata_tool = tool_factory(
        "run_metadata",
        "Extracts EXIF/XMP/IPTC/PNG metadata via ExifTool: generative tool fingerprints, SD parameters, "
        "ComfyUI workflow JSON, DigitalSourceType, software/creator chain, camera capture profile, "
        "GPS/place tags, C2PA, MIME/container checks, and workflow indicators (stripped vs camera-like). "
        "Output uses metadata_ai_tier; missing GPS is not standalone proof of fakery.",
        run_metadata,
    )
    ocr_tool = tool_factory(
        "run_ocr_string",
        "Runs Tesseract OCR on the image and analyzes extracted text for AI watermarks, prompt leftovers, suspicious URLs, and PII.",
        run_ocr_string,
    )
    visual_tool = tool_factory(
        "run_visual_forensics",
        "Computes ELA, Laplacian sharpness, noise residual, JPEG block-grid score, and FFT periodicity.",
        run_visual_forensics,
    )
    image_quality_tool = tool_factory(
        "run_image_quality",
        "Measures resolution, bytes-per-pixel compression, multi-quality ELA re-encoding hints, "
        "and flags when quality is too poor for a confident automated verdict.",
        run_image_quality,
    )
    face_tool = tool_factory(
        "run_face_region",
        "Detects faces, flags partial/cropped faces at image edges, small faces, and compares "
        "per-face sharpness/noise against the background.",
        run_face_region,
    )

    crew_manager = Agent(
        role="Crew Manager Agent",
        goal=(
            "Supervise the full agentic deepfake investigation: delegate tasks to every specialist, "
            "monitor their structured outputs, coordinate Evidence Fusion, and deliver the final "
            "supervisor decision with a calibrated confidence score."
        ),
        backstory=(
            "You are the supervising lead on a multi-agent forensic crew. You assign work, track completion, "
            "resolve disagreements between agents, and sign off on the fused verdict. You never invent "
            "forensic metrics—only interpret evidence already returned by tools. " + GUARDRAIL
        ),
        allow_delegation=True,
        **common,
    )

    local_model_agent = Agent(
        role="Local Model Agent",
        goal="Run the local TensorFlow EfficientNetB7+attention detector on the upload and report its softmax verdict.",
        backstory=(
            "You operate the in-house deepfake classifier. You may only state numbers that come "
            "from the tool output JSON. " + GUARDRAIL
        ),
        tools=[local_tool],
        allow_delegation=False,
        **common,
    )

    sightengine_agent = Agent(
        role="Sightengine Verification Agent",
        goal="Cross-check the upload against the external Sightengine AI-image and deepfake models.",
        backstory=(
            "You provide an independent, third-party signal. You only restate the JSON the API "
            "returned. " + GUARDRAIL
        ),
        tools=[sightengine_tool],
        allow_delegation=False,
        **common,
    )

    metadata_forensics_agent = Agent(
        role="Metadata Forensics Agent",
        goal="Extract and interpret EXIF/XMP/IPTC metadata to find generative-AI tool signatures or missing/inconsistent fields.",
        backstory=(
            "You are a digital forensics analyst. You read structured metadata and never guess values "
            "that are not in the tool output. Treat absent embedded GPS and filesystem-oriented "
            "timestamps (e.g. file last written) as neutral context unless other evidence ties them to "
            "tampering; they are not standalone deepfake indicators. "
            "Respect metadata_ai_tier in tool JSON: definitive = SD Parameters or declared generative "
            "DigitalSourceType; strong = distinctive strings; weak = ambiguous tokens requiring pixel/model "
            "confirmation. " + GUARDRAIL
        ),
        tools=[metadata_tool],
        allow_delegation=False,
        **common,
    )

    ocr_string_agent = Agent(
        role="OCR Agent",
        goal="Read visible text and flag AI watermarks, prompt leftovers, suspicious URLs/emails, and unusual character patterns.",
        backstory=(
            "You analyze visible text inside images for synthetic-content signals. " + GUARDRAIL
        ),
        tools=[ocr_tool],
        allow_delegation=False,
        **common,
    )

    visual_forensics_agent = Agent(
        role="Noise and Sharpness Analysis Agent",
        goal="Compute noise, ELA, Laplacian sharpness, JPEG block grid, and FFT signals that indicate synthetic or re-processed imagery.",
        backstory=(
            "You are a visual forensics specialist using deterministic numerical metrics. "
            + GUARDRAIL
        ),
        tools=[visual_tool],
        allow_delegation=False,
        **common,
    )

    image_quality_agent = Agent(
        role="Image Quality & Compression Agent",
        goal=(
            "Assess resolution, JPEG compression, and re-encoding history; flag when quality "
            "is too low for reliable deepfake screening."
        ),
        backstory=(
            "You specialize in upload quality: low resolution, heavy compression, and messenger "
            "re-saves that hide generative artifacts. " + GUARDRAIL
        ),
        tools=[image_quality_tool],
        allow_delegation=False,
        **common,
    )

    face_region_agent = Agent(
        role="Noise and Sharpness Analysis Agent",
        goal=(
            "Detect faces and partial/cropped faces; compare per-face sharpness and texture "
            "against the background to flag localized editing."
        ),
        backstory=(
            "You focus on face-region deepfakes: edge-cropped partial faces, small faces, and "
            "texture mismatch vs background. " + GUARDRAIL
        ),
        tools=[face_tool],
        allow_delegation=False,
        **common,
    )

    evidence_fusion_agent = Agent(
        role="Evidence Fusion Agent",
        goal="Combine all agent reports into a calibrated final verdict, risk level, and contradictions list.",
        backstory=(
            "You aggregate evidence into a structured decision. The deterministic fusion result is "
            "the source of truth; you only restate it in plain English. " + GUARDRAIL
        ),
        allow_delegation=False,
        **common,
    )

    report_writer_agent = Agent(
        role="Report Writer Agent",
        goal="Write the final user-facing explanation sections referencing only evidence already present in the agent reports.",
        backstory=(
            "You write concise, professional explanation sections suitable for a UI panel and a PDF "
            "report. Never invent metrics or claims. " + GUARDRAIL
        ),
        allow_delegation=False,
        **common,
    )

    return {
        "crew_manager": crew_manager,
        "local_model": local_model_agent,
        "sightengine": sightengine_agent,
        "metadata": metadata_forensics_agent,
        "ocr": ocr_string_agent,
        "visual_forensics": visual_forensics_agent,
        "image_quality": image_quality_agent,
        "face_region": face_region_agent,
        "evidence_fusion": evidence_fusion_agent,
        "report_writer": report_writer_agent,
    }


AGENT_DISPLAY_NAMES: Dict[str, str] = {
    "crew_manager": "Crew Manager Agent",
    "local_model": "Local Model Agent",
    "sightengine": "Sightengine Agent",
    "metadata": "Metadata Agent",
    "ocr": "OCR Agent",
    "visual_forensics": "Noise and Sharpness Analysis Agent",
    "image_quality": "Image Quality & Compression Agent",
    "face_region": "Noise and Sharpness Analysis Agent",
    "evidence_fusion": "Evidence Fusion Agent",
    "report_writer": "Report Writer Agent",
}
