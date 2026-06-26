"""Metadata Forensics Agent tool - ExifTool / file / identify wrapper.

Reads EXIF/XMP/IPTC metadata, camera/software signatures, timestamps, GPS,
and AI-tool fingerprints (Stable Diffusion `parameters`, Midjourney
`Description`, Adobe Firefly Content Credentials, etc.).

Gracefully skips when the binaries are not installed - returns
status=skipped with a helpful limitation message instead of failing.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from .safety import run_with_timeout

logger = logging.getLogger(__name__)

# Long / distinctive tool strings: scan including Description (e.g. Midjourney prompts).
STRONG_AI_NEEDLES = (
    "stable diffusion",
    "stable-diffusion",
    "stablediffusion",
    "automatic1111",
    "a1111",
    "sd-webui",
    "comfyui",
    "midjourney",
    "dall-e",
    "dalle",
    "invokeai",
    "runway ml",
    "runwayml",
    "novelai",
    "kandinsky",
    "black forest",
    "black-forest-labs",
    "fooocus",
    "tensor.art",
    "tensorart",
    "civitai",
    "huggingface",
    "replicate",
    "pixai",
    "seaart",
    "bing image creator",
    "adobe firefly",
    "generative fill",
    "text-to-image",
    "txt2img",
    "img2img",
)

# Short or vendor-generic tokens: word-boundary match in restricted fields only.
AMBIGUOUS_AI_NEEDLES = (
    "flux",
    "openai",
    "imagen",
    "firefly",
    "ideogram",
    "leonardo",
    "playgroundai",
    "sora",
    "veo",
    "gemini",
    "copilot",
)

# EXIF/XMP keys checked for tool names and prompt-like text (not only a fixed list).
PRIMARY_TOOL_FIELDS = (
    "Parameters",
    "parameters",
    "Comment",
    "UserComment",
    "Software",
    "ImageDescription",
    "DigitalSourceType",
    "Description",
    "Artist",
    "Copyright",
    "PNG:Author",
    "PNG:Description",
    "PNG:Comment",
    "XMP:Creator",
    "XMP:Title",
    "XMP:Description",
    "XMP:Instructions",
    "IPTC:Keywords",
    "IPTC:Caption-Abstract",
    "ProcessingSoftware",
    "HistorySoftwareAgent",
    "CreatorTool",
)

# Stable Diffusion / A1111-style parameter lines often appear in any text field.
SD_PARAMETER_MARKERS = (
    "steps:",
    "sampler:",
    "cfg scale",
    "seed:",
    "negative prompt:",
    "model hash",
    "clip skip",
    "denoising strength",
)

# ComfyUI / workflow JSON hints in metadata values.
WORKFLOW_JSON_MARKERS = (
    '"class_type"',
    '"nodes"',
    "comfy",
    "workflow",
)

FORENSIC_SUBSET_KEYS = [
    "File:FileType",
    "File:MIMEType",
    "File:ImageWidth",
    "File:ImageHeight",
    "EXIF:Orientation",
    "EXIF:Make",
    "EXIF:Model",
    "EXIF:LensModel",
    "EXIF:FocalLength",
    "EXIF:ExposureTime",
    "EXIF:FNumber",
    "EXIF:ISO",
    "EXIF:Flash",
    "EXIF:WhiteBalance",
    "EXIF:DateTimeOriginal",
    "EXIF:CreateDate",
    "EXIF:ModifyDate",
    "EXIF:Software",
    "EXIF:Artist",
    "EXIF:Copyright",
    "EXIF:UserComment",
    "EXIF:ImageUniqueID",
    "XMP:CreatorTool",
    "XMP:DigitalSourceType",
    "XMP:Creator",
    "XMP:Rights",
    "XMP:Location",
    "XMP:City",
    "XMP:State",
    "XMP:Country",
    "GPS:GPSLatitude",
    "GPS:GPSLongitude",
    "PNG:Author",
    "PNG:Description",
    "IPTC:Keywords",
]


def _word_token_match(haystack_lower: str, needle_lower: str) -> bool:
    """True if `needle` appears as its own token (not inside another word)."""
    return (
        re.search(
            rf"(?<![a-z0-9]){re.escape(needle_lower)}(?![a-z0-9])",
            haystack_lower,
        )
        is not None
    )


def _collect_ai_needle_hits(
    exif: Dict[str, Any], software_value: str
) -> Tuple[List[str], List[str]]:
    """Return (strong_hits, ambiguous_hits). Strong scan includes Description for long prompts."""
    desc = str(exif.get("Description", "")).lower()
    primary = (
        " ".join(str(exif.get(k, "")) for k in PRIMARY_TOOL_FIELDS).lower()
        + " "
        + software_value.lower()
    )
    wide = primary + " " + desc
    strong: List[str] = []
    for n in STRONG_AI_NEEDLES:
        nl = n.lower()
        if nl in wide:
            strong.append(n)
    ambiguous: List[str] = []
    for n in AMBIGUOUS_AI_NEEDLES:
        nl = n.lower()
        if _word_token_match(primary, nl):
            ambiguous.append(n)
    return strong, ambiguous


def _first_exif(exif: Dict[str, Any], *keys: str) -> Any:
    for k in keys:
        v = exif.get(k)
        if v is not None and str(v).strip() != "":
            return v
    return None


def _text_has_sd_markers(text: str) -> bool:
    t = text.lower()
    hits = [m for m in SD_PARAMETER_MARKERS if m in t]
    return len(hits) >= 2 or ("steps:" in t and "sampler:" in t)


def _text_has_workflow_json(text: str) -> bool:
    t = text.lower()
    return sum(1 for m in WORKFLOW_JSON_MARKERS if m in t) >= 2


def _scan_exif_generative_text(exif: Dict[str, Any]) -> Dict[str, Any]:
    """Scan all tag values for SD parameter lines, workflow JSON, and prompt-like keys."""
    sd_fields: List[str] = []
    workflow_fields: List[str] = []
    prompt_like: Dict[str, str] = {}
    for key, val in exif.items():
        if val is None:
            continue
        s = str(val).strip()
        if not s or len(s) > 8000:
            continue
        kl = key.lower()
        if _text_has_sd_markers(s):
            sd_fields.append(key)
        if _text_has_workflow_json(s):
            workflow_fields.append(key)
        if any(
            p in kl
            for p in ("prompt", "parameters", "comment", "description", "workflow", "negative")
        ):
            if len(s) <= 500:
                prompt_like[key] = s
            else:
                prompt_like[key] = s[:500] + "…"
    return {
        "sd_parameter_fields": sd_fields,
        "workflow_json_fields": workflow_fields,
        "prompt_like_snippets": prompt_like,
    }


def _build_capture_profile(exif: Dict[str, Any]) -> Dict[str, Any]:
    return {
        k: v
        for k, v in {
            "make": _first_exif(exif, "EXIF:Make", "Make", "IFD0:Make"),
            "model": _first_exif(exif, "EXIF:Model", "Model", "IFD0:Model"),
            "lens": _first_exif(exif, "EXIF:LensModel", "LensModel"),
            "focal_length": _first_exif(exif, "EXIF:FocalLength", "FocalLength"),
            "exposure_time": _first_exif(exif, "EXIF:ExposureTime", "ExposureTime"),
            "f_number": _first_exif(exif, "EXIF:FNumber", "FNumber"),
            "iso": _first_exif(exif, "EXIF:ISO", "ISO"),
            "flash": _first_exif(exif, "EXIF:Flash", "Flash"),
            "white_balance": _first_exif(exif, "EXIF:WhiteBalance", "WhiteBalance"),
            "orientation": _first_exif(exif, "EXIF:Orientation", "Orientation"),
            "artist": _first_exif(exif, "EXIF:Artist", "Artist"),
            "copyright": _first_exif(exif, "EXIF:Copyright", "Copyright"),
            "image_unique_id": _first_exif(exif, "EXIF:ImageUniqueID", "ImageUniqueID"),
        }.items()
        if v is not None and str(v).strip() != ""
    }


def _build_location_profile(
    exif: Dict[str, Any], gps_lat: Any, gps_lon: Any
) -> Dict[str, Any]:
    loc = {
        k: v
        for k, v in {
            "location": _first_exif(exif, "XMP:Location", "Location"),
            "city": _first_exif(exif, "XMP:City", "City", "IPTC:City"),
            "state": _first_exif(exif, "XMP:State", "State", "IPTC:Province-State"),
            "country": _first_exif(exif, "XMP:Country", "Country", "IPTC:Country-PrimaryLocationName"),
            "sublocation": _first_exif(exif, "XMP:Sub-location", "Sub-location"),
        }.items()
        if v is not None and str(v).strip() != ""
    }
    if gps_lat is not None and gps_lon is not None:
        loc["latitude"] = gps_lat
        loc["longitude"] = gps_lon
    return loc


def _build_provenance_chain(exif: Dict[str, Any], software_value: str) -> Dict[str, Any]:
    chain = {
        k: v
        for k, v in {
            "software": software_value
            or _first_exif(exif, "EXIF:Software", "XMP:Software", "Software"),
            "creator_tool": _first_exif(exif, "XMP:CreatorTool", "CreatorTool"),
            "processing_software": _first_exif(exif, "ProcessingSoftware", "EXIF:ProcessingSoftware"),
            "history_software_agent": _first_exif(exif, "XMP:HistorySoftwareAgent", "HistorySoftwareAgent"),
            "digital_source_type": _first_exif(exif, "XMP:DigitalSourceType", "DigitalSourceType"),
            "creator": _first_exif(exif, "XMP:Creator", "Creator"),
            "rights": _first_exif(exif, "XMP:Rights", "Rights"),
            "document_id": _first_exif(exif, "XMP:DocumentID", "DocumentID"),
            "derived_from": _first_exif(exif, "XMP:DerivedFrom", "DerivedFrom"),
            "png_author": _first_exif(exif, "PNG:Author"),
            "png_description": _first_exif(exif, "PNG:Description"),
        }.items()
        if v is not None and str(v).strip() != ""
    }
    return chain


def _workflow_indicators(
    exif: Dict[str, Any],
    key_count: int,
    make: Any,
    model_tag: Any,
    software_value: str,
    has_sd_parameters: bool,
    generative_scan: Dict[str, Any],
) -> Dict[str, Any]:
    sw = software_value.lower()
    editor_apps = ("photoshop", "lightroom", "gimp", "affinity", "pixelmator", "snapseed")
    indicators: Dict[str, Any] = {
        "metadata_stripped": key_count < 12 and not make and not model_tag,
        "minimal_jfif_only": key_count < 18 and not make,
        "camera_like": bool(make or model_tag),
        "editor_detected": any(e in sw for e in editor_apps) if sw else False,
        "sd_parameter_fields": bool(generative_scan.get("sd_parameter_fields")),
        "workflow_json_in_metadata": bool(generative_scan.get("workflow_json_fields")),
        "has_embedded_parameters_tag": has_sd_parameters,
    }
    return indicators


def _which(name: str, override: Optional[str] = None) -> Optional[str]:
    if override and shutil.os.path.isfile(override):
        return override
    return shutil.which(name)


def _run(cmd: List[str], timeout: int) -> Optional[str]:
    code, stdout, stderr = run_with_timeout(cmd, timeout)
    if code != 0 and not stdout:
        logger.warning("%s exited %s: %s", cmd[0], code, stderr.strip()[:200])
        return None
    return stdout


def _average_hash_hex(pil_image) -> str:
    """Simple perceptual hash (aHash) for duplicate-image lookup."""
    try:
        small = pil_image.convert("L").resize((8, 8), Image.Resampling.LANCZOS)
        pixels = list(small.getdata())
        if not pixels:
            return ""
        avg = sum(pixels) / len(pixels)
        bits = "".join("1" if p >= avg else "0" for p in pixels)
        return f"{int(bits, 2):016x}"
    except Exception:
        return ""


def _run_c2pa(image_path: str, timeout: int) -> Dict[str, Any]:
    """Optional Content Credentials check via `c2patool` if available."""
    bin_path = shutil.which("c2patool")
    if not bin_path:
        return {"available": False, "summary": "c2patool not installed"}
    out_json = f"{image_path}.c2pa.json"
    code, stdout, stderr = run_with_timeout([bin_path, image_path, "--detailed", "--output", out_json], timeout)
    if code != 0:
        return {
            "available": True,
            "summary": "c2patool execution failed",
            "error": (stderr or stdout or "").strip()[:300],
        }
    try:
        if os.path.isfile(out_json):
            payload = json.loads(open(out_json, "r", encoding="utf-8").read())
        else:
            payload = {}
        manifests = payload.get("manifests") if isinstance(payload, dict) else None
        manifest_count = len(manifests) if isinstance(manifests, dict) else 0
        active_manifest = payload.get("active_manifest") if isinstance(payload, dict) else None
        return {
            "available": True,
            "summary": "content credentials parsed",
            "manifest_count": manifest_count,
            "active_manifest": active_manifest,
            "raw": payload if manifest_count > 0 else {},
        }
    except Exception as exc:
        return {"available": True, "summary": "c2pa parse failed", "error": str(exc)[:200]}


def run_metadata(ctx) -> Dict[str, Any]:
    started = time.time()
    findings: List[str] = []
    limitations: List[str] = []
    data: Dict[str, Any] = {}
    score: Optional[float] = None
    available_tools: List[str] = []

    exiftool_path = _which("exiftool", ctx.settings.exiftool_path)
    file_path = _which("file")
    identify_path = _which("identify")

    if not exiftool_path:
        limitations.append("ExifTool not installed; metadata findings are limited.")
    else:
        available_tools.append("exiftool")
    if not file_path:
        limitations.append("`file` not installed; MIME ground-truth check skipped.")
    else:
        available_tools.append("file")
    if not identify_path:
        limitations.append("ImageMagick `identify` not installed; container inspection skipped.")
    else:
        available_tools.append("identify")

    if not exiftool_path and not file_path and not identify_path:
        phash = _average_hash_hex(ctx.pil_image)
        if phash:
            data["perceptual_hash"] = phash
        data["metadata_key_count"] = 0
        data["container_only"] = {
            "width": ctx.width,
            "height": ctx.height,
            "mime_reported": ctx.mime,
            "sha256": ctx.sha256,
        }
        findings.append(
            "No ExifTool/file/identify binaries on PATH; only container dimensions and perceptual hash were computed."
        )
        limitations.append(
            "Run scripts/install-analysis-deps-ubuntu.sh to install exiftool, file, and imagemagick."
        )
        return {
            "status": "completed",
            "score": None,
            "summary": "Metadata CLI tools unavailable; minimal container-only profile recorded.",
            "findings": findings,
            "limitations": limitations,
            "data": data,
            "error": None,
            "duration_ms": int((time.time() - started) * 1000),
        }

    timeout = ctx.settings.tool_timeout_seconds

    exif: Dict[str, Any] = {}
    if exiftool_path:
        out = _run([exiftool_path, "-j", "-n", "-G1", str(ctx.image_path)], timeout)
        if out:
            try:
                parsed = json.loads(out)
                if isinstance(parsed, list) and parsed:
                    exif = parsed[0]
            except Exception:
                logger.exception("Failed to parse exiftool JSON.")
        data["exiftool"] = exif

    if file_path:
        out = _run([file_path, "--mime-type", "-b", str(ctx.image_path)], timeout)
        true_mime = (out or "").strip()
        data["true_mime"] = true_mime
        if true_mime:
            findings.append(f"File MIME type: {true_mime}.")
        if true_mime and ctx.mime and ctx.mime != true_mime and ctx.mime != "image/unknown":
            findings.append(f"Container MIME '{true_mime}' differs from PIL-reported '{ctx.mime}'.")

    if identify_path:
        out = _run([identify_path, "-format", "%m %w %h %[colorspace] %q\n", str(ctx.image_path)], timeout)
        data["identify"] = (out or "").strip()
        if data["identify"]:
            findings.append(f"Image container: {data['identify']}.")

    c2pa = _run_c2pa(str(ctx.image_path), timeout)
    data["c2pa"] = c2pa
    c2pa_manifest_positive = False
    if c2pa.get("available"):
        if (c2pa.get("manifest_count") or 0) > 0:
            findings.append(
                f"Content Credentials present ({c2pa.get('manifest_count')} manifest(s))."
            )
            c2pa_manifest_positive = True
        else:
            findings.append("No signed Content Credentials manifest detected.")

    phash = _average_hash_hex(ctx.pil_image)
    if phash:
        data["perceptual_hash"] = phash
        findings.append(f"Perceptual hash (aHash): {phash}.")

    has_exif_block = bool(exif)
    data["metadata_key_count"] = len(exif)
    if not has_exif_block and exiftool_path:
        findings.append(
            "No EXIF/XMP/IPTC metadata present (typical after social re-uploads, messengers, or export; sometimes stripped in generative workflows—use pixel and model evidence to conclude)."
        )

    software_value = ""
    for key in ("EXIF:Software", "XMP:Software", "Software", "IFD0:Software"):
        v = exif.get(key)
        if v:
            software_value = str(v)
            break
    if software_value:
        data["software"] = software_value
        findings.append(f"Software tag: {software_value}.")

    make = exif.get("EXIF:Make") or exif.get("Make") or exif.get("IFD0:Make")
    model_tag = exif.get("EXIF:Model") or exif.get("Model") or exif.get("IFD0:Model")
    if make or model_tag:
        data["camera"] = {"make": make, "model": model_tag}
        findings.append(f"Camera metadata present: make='{make}', model='{model_tag}'.")

    gps = {k: v for k, v in exif.items() if k.startswith("GPS:")}
    if gps:
        data["gps"] = gps
        findings.append(
            f"Embedded GPS tags present ({len(gps)} fields); coordinates reflect device/app settings when the image was saved, not pixel-level authenticity."
        )
    else:
        findings.append(
            "No embedded GPS tags (common when location was disabled, EXIF was stripped, or the image was re-shared; neutral—not a manipulation signal by itself)."
        )

    gps_lat = (
        exif.get("GPS:GPSLatitude")
        or exif.get("GPSLatitude")
        or exif.get("Composite:GPSLatitude")
    )
    gps_lon = (
        exif.get("GPS:GPSLongitude")
        or exif.get("GPSLongitude")
        or exif.get("Composite:GPSLongitude")
    )
    if gps_lat is not None and gps_lon is not None:
        try:
            lat_f = float(gps_lat)
            lon_f = float(gps_lon)
            lat_ref = str(
                exif.get("GPS:GPSLatitudeRef")
                or exif.get("Composite:GPSLatitudeRef")
                or ""
            ).upper()
            lon_ref = str(
                exif.get("GPS:GPSLongitudeRef")
                or exif.get("Composite:GPSLongitudeRef")
                or ""
            ).upper()
            if lat_ref == "S" and lat_f > 0:
                lat_f = -lat_f
            if lon_ref == "W" and lon_f > 0:
                lon_f = -lon_f
            lat_hem = "S" if lat_f < 0 else "N"
            lon_hem = "W" if lon_f < 0 else "E"
            data["gps_coordinates"] = {
                "lat": gps_lat,
                "lon": gps_lon,
                "lat_decimal": round(lat_f, 6),
                "lon_decimal": round(lon_f, 6),
                "display": f"{abs(lat_f):.4f}° {lat_hem}, {abs(lon_f):.4f}° {lon_hem}",
            }
        except (TypeError, ValueError):
            data["gps_coordinates"] = {"lat": gps_lat, "lon": gps_lon}

    # Keep multiple time candidates for auditability (capture, create, file-system).
    date_candidates = {
        "date_time_original": _first_exif(
            exif,
            "EXIF:DateTimeOriginal",
            "IFD0:DateTimeOriginal",
            "DateTimeOriginal",
        ),
        "create_date": _first_exif(exif, "EXIF:CreateDate", "IFD0:CreateDate", "CreateDate"),
        "modify_date": _first_exif(exif, "EXIF:ModifyDate", "IFD0:ModifyDate", "ModifyDate"),
        "file_modify_date": _first_exif(exif, "File:FileModifyDate", "FileModifyDate"),
    }
    date_candidates = {k: v for k, v in date_candidates.items() if v}
    if date_candidates:
        data["date_candidates"] = date_candidates
        data["create_date"] = (
            date_candidates.get("date_time_original")
            or date_candidates.get("create_date")
            or date_candidates.get("file_modify_date")
        )
        findings.append(
            "Embedded time fields (interpret separately—file_modify_date is last file write on disk, not necessarily shutter time): "
            + ", ".join(f"{k}={v}" for k, v in date_candidates.items())
            + "."
        )

    data["deepfake_metadata_context"] = {
        "gps_embedded": bool(gps_lat is not None and gps_lon is not None),
        "time_fields_present": bool(date_candidates),
        "role": (
            "File tags help with when and where the photo was saved. Missing GPS or odd dates alone "
            "do not mean the image is fake."
        ),
    }

    software_chain = _build_provenance_chain(exif, software_value)
    if software_chain:
        data["software_chain"] = software_chain

    capture_profile = _build_capture_profile(exif)
    if capture_profile:
        data["capture_profile"] = capture_profile

    location_profile = _build_location_profile(exif, gps_lat, gps_lon)
    if location_profile:
        data["location_profile"] = location_profile
        place_parts = [
            str(location_profile.get(k, ""))
            for k in ("location", "city", "state", "country")
            if location_profile.get(k)
        ]
        if place_parts:
            findings.append(f"Place tags in metadata: {', '.join(place_parts)}.")

    generative_scan = _scan_exif_generative_text(exif) if exif else {}
    if generative_scan.get("sd_parameter_fields"):
        fields = ", ".join(generative_scan["sd_parameter_fields"][:4])
        findings.append(
            f"Stable-Diffusion-style parameter text in metadata field(s): {fields}."
        )
    if generative_scan.get("workflow_json_fields"):
        fields = ", ".join(generative_scan["workflow_json_fields"][:4])
        findings.append(f"Possible ComfyUI/workflow JSON in metadata field(s): {fields}.")

    forensic_subset = {
        k: exif[k]
        for k in FORENSIC_SUBSET_KEYS
        if k in exif and exif.get(k) not in (None, "")
    }
    if forensic_subset:
        data["forensic_metadata"] = forensic_subset

    iptc_keywords = _first_exif(exif, "IPTC:Keywords", "Keywords")
    if iptc_keywords:
        data["iptc_keywords"] = iptc_keywords

    strong_hits, amb_hits = _collect_ai_needle_hits(exif, software_value)
    data["ai_metadata_hits"] = {
        "strong": sorted(set(strong_hits)),
        "ambiguous": sorted(set(amb_hits)),
    }

    parameters_raw = exif.get("Parameters") or exif.get("parameters")
    has_sd_parameters = isinstance(parameters_raw, str) and bool(parameters_raw.strip())
    if has_sd_parameters:
        data["sd_parameters"] = parameters_raw

    has_sd_markers_elsewhere = bool(generative_scan.get("sd_parameter_fields"))
    has_workflow_json = bool(generative_scan.get("workflow_json_fields"))

    workflow = _workflow_indicators(
        exif,
        len(exif),
        make,
        model_tag,
        software_value,
        has_sd_parameters,
        generative_scan,
    )
    data["workflow_indicators"] = workflow
    if workflow.get("metadata_stripped"):
        findings.append(
            "Metadata profile looks stripped or minimal (common after messengers/re-uploads; weak signal alone)."
        )
    if workflow.get("editor_detected"):
        findings.append("Image metadata references a desktop/mobile editor (post-processing workflow).")

    data["generative_scan"] = generative_scan
    data["deepfake_metadata_profile"] = {
        "generative": {
            "ai_hits_strong": [],
            "ai_hits_ambiguous": [],
            "sd_parameters_present": has_sd_parameters,
            "sd_markers_in_other_fields": has_sd_markers_elsewhere,
            "workflow_json_present": has_workflow_json,
            "prompt_like_snippets": generative_scan.get("prompt_like_snippets") or {},
        },
        "provenance": software_chain,
        "capture": capture_profile,
        "location": location_profile,
        "integrity": {
            "true_mime": data.get("true_mime"),
            "identify": data.get("identify"),
            "c2pa_manifest_count": c2pa.get("manifest_count") if c2pa.get("available") else None,
        },
        "workflow": workflow,
    }

    digital_source = exif.get("XMP:DigitalSourceType") or exif.get("DigitalSourceType")
    ds_generative = False
    if digital_source:
        data["digital_source_type"] = digital_source
        ds_l = str(digital_source).lower()
        ds_generative = (
            "trained" in ds_l or "generative" in ds_l or "algorithmic" in ds_l
        )
        if ds_generative:
            findings.append(f"C2PA/IPTC DigitalSourceType reports: {digital_source}.")

    metadata_ai_tier = "none"
    ai_boost = False

    if has_sd_parameters:
        findings.append("Stable Diffusion 'Parameters' field present in metadata.")
        score = max(score or 0.0, 0.95)
        metadata_ai_tier = "definitive_parameters"
        ai_boost = True
    elif has_sd_markers_elsewhere:
        findings.append(
            "Stable-Diffusion-style generation parameters detected in embedded metadata text."
        )
        score = max(score or 0.0, 0.92)
        metadata_ai_tier = "definitive_sd_markers"
        ai_boost = True
    elif has_workflow_json:
        findings.append("ComfyUI-style workflow structure detected in metadata.")
        score = max(score or 0.0, 0.90)
        metadata_ai_tier = "definitive_workflow_json"
        ai_boost = True
    elif ds_generative:
        score = max(score or 0.0, 0.95)
        metadata_ai_tier = "definitive_digital_source_type"
        ai_boost = True
    elif strong_hits:
        findings.append(
            "High-specificity AI or generator reference in metadata text: "
            + ", ".join(sorted(set(strong_hits)))
            + "."
        )
        score = max(score or 0.0, 0.90)
        metadata_ai_tier = "strong_text_match"
        ai_boost = True
    elif amb_hits:
        findings.append(
            "Possible generative-workflow token(s) (word-scoped in tool fields; low specificity): "
            + ", ".join(sorted(set(amb_hits)))
            + "."
        )
        score = max(score or 0.0, 0.48)
        metadata_ai_tier = "weak_text_match"
        ai_boost = True

    if not ai_boost:
        if has_exif_block and (make or model_tag) and not software_value:
            score = 0.10
        elif not has_exif_block:
            score = 0.38
        else:
            score = 0.22

    if c2pa_manifest_positive and metadata_ai_tier in ("none", "weak_text_match"):
        score = min(score or 1.0, 0.20)

    data["metadata_ai_tier"] = metadata_ai_tier
    prof = data.get("deepfake_metadata_profile")
    if isinstance(prof, dict) and isinstance(prof.get("generative"), dict):
        prof["generative"]["ai_hits_strong"] = sorted(set(strong_hits))
        prof["generative"]["ai_hits_ambiguous"] = sorted(set(amb_hits))

    ctx_ob = data.setdefault("deepfake_metadata_context", {})
    if isinstance(ctx_ob, dict):
        ctx_ob["metadata_ai_tier"] = metadata_ai_tier
        ctx_ob["scoring_note"] = (
            "Synthetic-related scores are tiered: definitive (SD Parameters, SD marker text, workflow JSON, "
            "or declared generative DigitalSourceType), strong tool strings, or weak ambiguous tokens. "
            "GPS/dates alone are not deepfake proof. Metadata alone cannot be 100% accurate."
        )

    duration_ms = int((time.time() - started) * 1000)

    summary = "Metadata neutral."
    if metadata_ai_tier == "definitive_parameters":
        summary = "Metadata includes Stable Diffusion parameters (strong generative signal)."
    elif metadata_ai_tier == "definitive_sd_markers":
        summary = "Metadata text includes Stable-Diffusion-style generation parameters."
    elif metadata_ai_tier == "definitive_workflow_json":
        summary = "Metadata includes ComfyUI-style workflow JSON."
    elif metadata_ai_tier == "definitive_digital_source_type":
        summary = "Metadata declares a trained or generative digital source type."
    elif metadata_ai_tier == "strong_text_match":
        summary = "Metadata text references generative tools or models (high-specificity match)."
    elif metadata_ai_tier == "weak_text_match":
        summary = (
            "Metadata may reference a generative workflow (low-specificity text only—confirm with model and pixel evidence)."
        )
    elif make or model_tag:
        summary = "Standard camera-style metadata present."
    elif not has_exif_block:
        summary = "Metadata stripped or absent."

    return {
        "status": "completed",
        "score": score,
        "summary": summary,
        "findings": findings,
        "limitations": limitations,
        "data": data,
        "error": None,
        "duration_ms": duration_ms,
    }
