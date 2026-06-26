"""CrewAI task definitions.

Evidence tasks run sequentially (`async_execution=False`) so OpenAI tool-calling
message chains stay valid under hierarchical or sequential process.

The Crew Manager Agent supervises (hierarchical) and signs off after fusion +
report. The deterministic runner in `runner.py` always re-executes tools after
kickoff so the HTTP payload uses fresh tool dicts.
"""

from __future__ import annotations

from typing import Any, Dict, List


def build_tasks(agents: Dict[str, Any]) -> List[Any]:
    from crewai import Task  # type: ignore

    local_task = Task(
        description=(
            "Use the run_local_model tool to score the uploaded image with the local TensorFlow detector. "
            "Return ONLY the JSON the tool produced, nothing else."
        ),
        expected_output="The exact JSON returned by run_local_model.",
        agent=agents["local_model"],
        async_execution=False,
    )

    sightengine_task = Task(
        description=(
            "Use the run_sightengine tool to call the Sightengine API. "
            "Return ONLY the JSON the tool produced, nothing else."
        ),
        expected_output="The exact JSON returned by run_sightengine.",
        agent=agents["sightengine"],
        async_execution=False,
    )

    metadata_task = Task(
        description=(
            "Use the run_metadata tool to extract EXIF/XMP/IPTC metadata and AI-tool fingerprints. "
            "The JSON includes interpretation context: missing GPS and file-modify times are neutral unless "
            "combined with other evidence. Return ONLY the JSON the tool produced, nothing else."
        ),
        expected_output="The exact JSON returned by run_metadata.",
        agent=agents["metadata"],
        async_execution=False,
    )

    ocr_task = Task(
        description=(
            "Use the run_ocr_string tool to read visible text and flag AI watermarks. "
            "Return ONLY the JSON the tool produced, nothing else."
        ),
        expected_output="The exact JSON returned by run_ocr_string.",
        agent=agents["ocr"],
        async_execution=False,
    )

    visual_task = Task(
        description=(
            "Use the run_visual_forensics tool to compute ELA, sharpness, noise, JPEG-grid, FFT. "
            "Return ONLY the JSON the tool produced, nothing else."
        ),
        expected_output="The exact JSON returned by run_visual_forensics.",
        agent=agents["visual_forensics"],
        async_execution=False,
    )

    image_quality_task = Task(
        description=(
            "Use the run_image_quality tool to assess resolution, compression, and re-encoding. "
            "Return ONLY the JSON the tool produced, nothing else."
        ),
        expected_output="The exact JSON returned by run_image_quality.",
        agent=agents["image_quality"],
        async_execution=False,
    )

    face_task = Task(
        description=(
            "Use the run_face_region tool to detect faces, partial/cropped faces, and compare "
            "per-face forensic metrics against the background. Return ONLY the JSON the tool produced."
        ),
        expected_output="The exact JSON returned by run_face_region.",
        agent=agents["face_region"],
        async_execution=False,
    )

    evidence_tasks = [
        local_task,
        sightengine_task,
        metadata_task,
        ocr_task,
        visual_task,
        image_quality_task,
        face_task,
    ]

    fusion_task = Task(
        description=(
            "Read the evidence JSON returned by every specialist agent above. Briefly describe in "
            "one paragraph what the agents found. Do not invent any metrics; restate values from the "
            "tool outputs only. Indicate clearly if any agents disagreed."
        ),
        expected_output="One paragraph of plain English describing the combined evidence.",
        agent=agents["evidence_fusion"],
        context=evidence_tasks,
    )

    report_task = Task(
        description=(
            "Using the fusion paragraph and the per-agent evidence, write 3 concise explanation sections "
            "for an end-user report: 'Detection summary', 'Per-agent contributions', and 'Limitations and "
            "next steps'. Do not invent metrics. If contradictions exist, recommend human review."
        ),
        expected_output=(
            "Three short markdown sections, separated by blank lines, each starting with a `### ` header."
        ),
        agent=agents["report_writer"],
        context=[fusion_task],
        async_execution=False,
    )

    manager_supervisor_task = Task(
        description=(
            "You are the Crew Manager Agent supervising an agentic deepfake investigation. "
            "Confirm the investigation plan for the uploaded image: delegate to Local Model Agent, "
            "Sightengine Agent, Metadata Agent, OCR Agent, Noise and Sharpness Analysis (visual + face), "
            "Image Quality & Compression Agent, then Evidence Fusion Agent and Report Writer Agent."
        ),
        expected_output="A short supervision plan (3-6 bullets).",
        agent=agents["crew_manager"],
        async_execution=False,
    )

    manager_decision_task = Task(
        description=(
            "As Crew Manager Agent, review ALL specialist outputs, the fusion summary, and the report sections. "
            "Deliver the supervisor decision: state whether you endorse the fused verdict, name the 2-3 "
            "strongest supporting agents, note disagreements, and give a confidence percentage 0-100. "
            "Use only evidence from prior tasks; never invent metrics."
        ),
        expected_output=(
            "Supervisor decision paragraph ending with 'Confidence: NN%' where NN is an integer 0-100."
        ),
        agent=agents["crew_manager"],
        context=[manager_supervisor_task, *evidence_tasks, fusion_task, report_task],
        async_execution=False,
    )

    return [manager_supervisor_task] + evidence_tasks + [fusion_task, report_task, manager_decision_task]
