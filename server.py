from __future__ import annotations

import asyncio
import base64
import csv
import io
import json
import logging
import mimetypes
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP
from PIL import Image

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("lmstudio-mcp-local")

mcp = FastMCP("lmstudio-local", json_response=True)

HTTP_TIMEOUT = httpx.Timeout(connect=10.0, read=300.0, write=300.0, pool=30.0)
DEFAULT_LONG_SIDE_BY_MODE = {
    "auto": 1344,
    "ocr": 1600,
    "overview": 1024,
}
AUTO_LOAD_CONFIG = {
    "context_length": 2048,
    "flash_attention": False,
    "offload_kv_cache_to_gpu": False,
    "eval_batch_size": 128,
    "echo_load_config": True,
}
SUPPORTED_PREPROCESS_MODES = {"off", "auto", "ocr", "overview"}
SUPPORTED_OUTPUT_FORMATS = {
    "png": "PNG",
    "jpeg": "JPEG",
}
SUPPORTED_FAILURE_POLICIES = {"error", "retry_downscale"}
SUPPORTED_ANALYSIS_PROFILES = {"fast", "balanced", "max_recall"}
SUPPORTED_ANALYSIS_RESPONSE_MODES = {"template", "json"}
RETRY_DOWNSCALE_LONG_SIDES = (1024, 896, 768)
RETRYABLE_CONTEXT_ERROR_FRAGMENTS = (
    "context",
    "prompt is too long",
    "too large",
    "too long",
    "exceed",
    "overflow",
)
RETRYABLE_CRASH_ERROR_FRAGMENTS = (
    "has crashed",
    "without additional information",
)
CONSERVATIVE_MODEL_MAX_LONG_SIDE = {
    "qwen/qwen3-vl-4b": 1024,
}
ANALYSIS_PROFILE_SETTINGS = {
    "fast": {
        "vision_preprocess_mode": "overview",
        "vision_max_long_side": 1024,
        "vision_preserve_text_detail": False,
        "run_crop_followups": "never",
    },
    "balanced": {
        "vision_preprocess_mode": "auto",
        "vision_max_long_side": None,
        "vision_preserve_text_detail": True,
        "run_crop_followups": "on_failure",
    },
    "max_recall": {
        "vision_preprocess_mode": "auto",
        "vision_max_long_side": None,
        "vision_preserve_text_detail": True,
        "run_crop_followups": "always",
    },
}
SCREENSHOT_ANALYSIS_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "screenshot_analysis",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "main_content": {"type": "string"},
                "ui_context": {"type": "array", "items": {"type": "string"}},
                "notable_text": {"type": "array", "items": {"type": "string"}},
                "overlays": {"type": "array", "items": {"type": "string"}},
                "confidence": {
                    "type": "string",
                    "enum": ["low", "medium", "high"],
                },
            },
            "required": [
                "main_content",
                "ui_context",
                "notable_text",
                "overlays",
                "confidence",
            ],
        },
    },
}
GENERIC_NOTABLE_TEXT_FRAGMENTS = (
    "ocr text contains",
    "ocr is",
    "ocr was",
    "ocr appears",
    "not reliable",
    "not accurate",
    "not readable",
    "unreliable",
)


def _base_url() -> str:
    return os.getenv("LMSTUDIO_BASE_URL", "http://127.0.0.1:3004").rstrip("/")


def _native_api_base() -> str:
    return f"{_base_url()}/api/v1"


def _openai_api_base() -> str:
    return f"{_base_url()}/v1"


def _api_token() -> str:
    return os.getenv("LMSTUDIO_API_TOKEN", "").strip()


def _headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    api_token = _api_token()
    if api_token:
        headers["Authorization"] = f"Bearer {api_token}"
    return headers


async def _get_json(url: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        response = await client.get(url, headers=_headers())
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = response.text.strip()
            if detail:
                raise RuntimeError(
                    f"LM Studio GET {url} failed with status {response.status_code}: {detail}"
                ) from exc
            raise
        data = response.json()
        if not isinstance(data, dict):
            raise RuntimeError(f"Expected JSON object from {url}, got {type(data)!r}")
        return data


async def _post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        response = await client.post(url, headers=_headers(), json=payload)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = response.text.strip()
            if detail:
                raise RuntimeError(
                    f"LM Studio POST {url} failed with status {response.status_code}: {detail}"
                ) from exc
            raise
        data = response.json()
        if not isinstance(data, dict):
            raise RuntimeError(f"Expected JSON object from {url}, got {type(data)!r}")
        return data


def _validate_native_model_list(data: dict[str, Any]) -> list[dict[str, Any]]:
    models = data.get("models")
    if not isinstance(models, list):
        raise RuntimeError("LM Studio native /api/v1/models response did not contain a models list.")
    return [model for model in models if isinstance(model, dict)]


async def _get_native_models() -> list[dict[str, Any]]:
    data = await _get_json(f"{_native_api_base()}/models")
    return _validate_native_model_list(data)


async def _get_openai_model_ids() -> list[str]:
    data = await _get_json(f"{_openai_api_base()}/models")
    items = data.get("data")
    if not isinstance(items, list):
        return []

    model_ids: list[str] = []
    for item in items:
        if isinstance(item, dict):
            model_id = item.get("id")
            if isinstance(model_id, str) and model_id.strip():
                model_ids.append(model_id)
    return model_ids


def _has_capability(model: dict[str, Any], capability: str) -> bool:
    capabilities = model.get("capabilities")
    return bool(isinstance(capabilities, dict) and capabilities.get(capability))


def _select_best_native_model(
    models: list[dict[str, Any]],
    *,
    require_vision: bool,
) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    for model in models:
        if model.get("type") != "llm":
            continue
        if require_vision and not _has_capability(model, "vision"):
            continue
        key = model.get("key")
        if not isinstance(key, str) or not key.strip():
            continue
        candidates.append(model)

    if not candidates:
        qualifier = "vision-capable " if require_vision else ""
        raise RuntimeError(f"No {qualifier}LLM models are available from /api/v1/models.")

    def sort_key(model: dict[str, Any]) -> tuple[bool, bool, int, str]:
        loaded = bool(model.get("loaded_instances"))
        trained_for_tool_use = _has_capability(model, "trained_for_tool_use")
        size_bytes = model.get("size_bytes")
        safe_size = size_bytes if isinstance(size_bytes, int) else 1 << 62
        display_name = model.get("display_name")
        safe_name = display_name if isinstance(display_name, str) else model["key"]
        return (not loaded, not trained_for_tool_use, safe_size, safe_name)

    return sorted(candidates, key=sort_key)[0]


async def _resolve_chat_model(
    requested_model: str | None,
    *,
    require_vision: bool,
) -> tuple[str, dict[str, Any]]:
    native_models = await _get_native_models()
    native_by_key = {
        model["key"]: model
        for model in native_models
        if isinstance(model.get("key"), str) and model["key"].strip()
    }
    openai_model_ids = await _get_openai_model_ids()

    if requested_model:
        native_model = native_by_key.get(requested_model)
        if native_model is None:
            raise RuntimeError(
                f"Model '{requested_model}' was not found in /api/v1/models. "
                "Use list_models() to choose a valid key."
            )
    else:
        native_model = _select_best_native_model(
            native_models,
            require_vision=require_vision,
        )
        requested_model = native_model["key"]

    if require_vision and not _has_capability(native_model, "vision"):
        raise RuntimeError(f"Model '{requested_model}' is not marked as vision-capable in /api/v1/models.")

    already_loaded = bool(native_model.get("loaded_instances"))
    auto_loaded = False
    if requested_model not in openai_model_ids and not already_loaded:
        logger.info(
            "Auto-loading model %s because /v1/models is empty or does not include it. Config=%s",
            requested_model,
            AUTO_LOAD_CONFIG,
        )
        await load_model(model=requested_model, **AUTO_LOAD_CONFIG)
        auto_loaded = True

    return requested_model, {
        "requested_model": requested_model,
        "auto_loaded": auto_loaded,
        "require_vision": require_vision,
        "loaded_instances_before_request": native_model.get("loaded_instances", []),
        "already_loaded": already_loaded,
        "source": "api/v1/models",
    }


def _extract_assistant_text(response_json: dict[str, Any]) -> str:
    choices = response_json.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""

    first = choices[0]
    if not isinstance(first, dict):
        return ""

    message = first.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content

        if isinstance(content, list):
            texts: list[str] = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                text = item.get("text")
                if isinstance(text, str):
                    texts.append(text)
            return "\n".join(texts).strip()

    text = first.get("text")
    if isinstance(text, str):
        return text

    return ""


def _extract_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None

    candidates = [stripped]
    fenced_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", stripped, re.DOTALL)
    if fenced_match:
        candidates.insert(0, fenced_match.group(1))

    object_match = re.search(r"\{.*\}", stripped, re.DOTALL)
    if object_match:
        candidates.append(object_match.group(0))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    return None


def _path_from_image_path(image_path: str) -> Path:
    path = Path(image_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Not a file: {path}")
    return path


def _mime_type_for_path(path: Path, image_format: str | None = None) -> str:
    mime_type, _ = mimetypes.guess_type(str(path))
    if mime_type:
        return mime_type

    if image_format:
        return Image.MIME.get(image_format.upper(), "application/octet-stream")

    return "application/octet-stream"


def _mime_type_for_output_format(output_format: str) -> str:
    return Image.MIME.get(output_format.upper(), "application/octet-stream")


def _data_url_from_bytes(raw_bytes: bytes, mime_type: str) -> str:
    encoded = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _bytes_from_data_url(data_url: str) -> bytes:
    prefix, encoded = data_url.split(",", 1)
    if ";base64" not in prefix:
        raise ValueError("Only base64 data URLs are supported.")
    return base64.b64decode(encoded)


def _to_data_url(image_path: str) -> str:
    path = _path_from_image_path(image_path)
    return _data_url_from_bytes(path.read_bytes(), _mime_type_for_path(path))


def _normalize_preprocess_mode(preprocess_mode: str) -> str:
    normalized = preprocess_mode.strip().lower()
    if normalized not in SUPPORTED_PREPROCESS_MODES:
        raise ValueError(
            "preprocess_mode must be one of 'off', 'auto', 'ocr', or 'overview'."
        )
    return normalized


def _normalize_failure_policy(failure_policy: str) -> str:
    normalized = failure_policy.strip().lower()
    if normalized not in SUPPORTED_FAILURE_POLICIES:
        raise ValueError("failure_policy must be one of 'error' or 'retry_downscale'.")
    return normalized


def _normalize_analysis_profile(profile: str) -> str:
    normalized = profile.strip().lower()
    if normalized not in SUPPORTED_ANALYSIS_PROFILES:
        raise ValueError("profile must be one of 'fast', 'balanced', or 'max_recall'.")
    return normalized


def _normalize_analysis_response_mode(response_mode: str) -> str:
    normalized = response_mode.strip().lower()
    if normalized not in SUPPORTED_ANALYSIS_RESPONSE_MODES:
        raise ValueError("response_mode must be one of 'template' or 'json'.")
    return normalized


def _resolve_output_format(output_format: str | None, image: Image.Image, path: Path) -> str:
    if output_format:
        normalized = output_format.strip().lower()
        if normalized not in SUPPORTED_OUTPUT_FORMATS:
            raise ValueError("output_format must be one of 'png' or 'jpeg'.")
        return SUPPORTED_OUTPUT_FORMATS[normalized]

    if image.format:
        image_format = image.format.upper()
        if image_format in {"PNG", "JPEG"}:
            return image_format

    suffix = path.suffix.lower().lstrip(".")
    if suffix in SUPPORTED_OUTPUT_FORMATS:
        return SUPPORTED_OUTPUT_FORMATS[suffix]

    return "PNG"


def _resolve_resize_target(
    preprocess_mode: str,
    max_long_side: int | None,
    preserve_text_detail: bool,
) -> int | None:
    if max_long_side is not None:
        if max_long_side <= 0:
            raise ValueError("max_long_side must be a positive integer when provided.")
        return max_long_side

    base_target = DEFAULT_LONG_SIDE_BY_MODE.get(preprocess_mode)

    if preprocess_mode == "off" or base_target is None:
        return None

    if preserve_text_detail and preprocess_mode == "auto" and max_long_side is None:
        base_target = 1600

    return base_target


def _validate_crop_box(crop_box: dict[str, Any] | None, image_size: tuple[int, int]) -> dict[str, int] | None:
    if crop_box is None:
        return None

    required_keys = {"x", "y", "width", "height"}
    if set(crop_box) != required_keys:
        raise ValueError("crop_box must contain exactly x, y, width, and height.")

    try:
        x = int(crop_box["x"])
        y = int(crop_box["y"])
        width = int(crop_box["width"])
        height = int(crop_box["height"])
    except (TypeError, ValueError) as exc:
        raise ValueError("crop_box values must be integers.") from exc

    if width <= 0 or height <= 0:
        raise ValueError("crop_box width and height must be positive.")

    image_width, image_height = image_size
    if x < 0 or y < 0:
        raise ValueError("crop_box x and y must be within the original image bounds.")
    if x >= image_width or y >= image_height:
        raise ValueError("crop_box origin must be within the original image bounds.")
    if x + width > image_width or y + height > image_height:
        raise ValueError("crop_box extends beyond the original image bounds.")

    return {
        "x": x,
        "y": y,
        "width": width,
        "height": height,
    }


def _encode_image_bytes(image: Image.Image, output_format: str, jpeg_quality: int) -> bytes:
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 1 and 100.")

    save_image = image
    save_kwargs: dict[str, Any] = {}

    if output_format == "JPEG":
        rgba_image = image.convert("RGBA")
        background = Image.new("RGBA", rgba_image.size, (255, 255, 255, 255))
        background.alpha_composite(rgba_image)
        save_image = background.convert("RGB")
        save_kwargs["quality"] = jpeg_quality
        save_kwargs["optimize"] = True
    elif output_format == "PNG" and image.mode == "P":
        save_image = image.convert("RGBA")

    buffer = io.BytesIO()
    save_image.save(buffer, format=output_format, **save_kwargs)
    return buffer.getvalue()


def _preprocess_error(path: Path, step: str, exc: Exception) -> RuntimeError:
    error = RuntimeError(f"Failed to preprocess image '{path}' during {step}: {exc}")
    error.__cause__ = exc
    return error


def _preprocess_image(
    image_path: str,
    preprocess_mode: str = "auto",
    max_long_side: int | None = None,
    preserve_text_detail: bool = False,
    crop_box: dict[str, Any] | None = None,
    output_format: str | None = None,
    jpeg_quality: int = 90,
) -> tuple[str, dict[str, Any]]:
    try:
        path = _path_from_image_path(image_path)
    except Exception as exc:
        raise _preprocess_error(Path(image_path), "path validation", exc)

    try:
        original_bytes = path.read_bytes()
    except Exception as exc:
        raise _preprocess_error(path, "reading source bytes", exc)

    try:
        normalized_mode = _normalize_preprocess_mode(preprocess_mode)
    except Exception as exc:
        raise _preprocess_error(path, "mode validation", exc)

    try:
        with Image.open(path) as opened_image:
            image = opened_image.copy()
            original_width, original_height = image.size
            original_format = (opened_image.format or path.suffix.lstrip(".") or "PNG").upper()
            original_mime_type = _mime_type_for_path(path, opened_image.format)
    except Exception as exc:
        raise _preprocess_error(path, "image load", exc)

    operations: list[str] = []

    try:
        applied_crop_box = _validate_crop_box(crop_box, image.size)
    except Exception as exc:
        raise _preprocess_error(path, "crop validation", exc)

    if applied_crop_box is not None:
        try:
            left = applied_crop_box["x"]
            top = applied_crop_box["y"]
            right = left + applied_crop_box["width"]
            bottom = top + applied_crop_box["height"]
            image = image.crop((left, top, right, bottom))
            operations.append("crop")
        except Exception as exc:
            raise _preprocess_error(path, "crop", exc)

    try:
        resize_target = _resolve_resize_target(
            preprocess_mode=normalized_mode,
            max_long_side=max_long_side,
            preserve_text_detail=preserve_text_detail,
        )
    except Exception as exc:
        raise _preprocess_error(path, "resize target resolution", exc)

    cropped_long_side = max(image.size)
    resize_applied = False
    if resize_target is not None and cropped_long_side > resize_target:
        try:
            scale = resize_target / float(cropped_long_side)
            new_width = max(1, round(image.width * scale))
            new_height = max(1, round(image.height * scale))
            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            resize_applied = True
            operations.append("resize")
        except Exception as exc:
            raise _preprocess_error(path, "resize", exc)

    try:
        resolved_output_format = _resolve_output_format(output_format, image, path)
    except Exception as exc:
        raise _preprocess_error(path, "output format resolution", exc)

    format_changed = resolved_output_format != original_format
    if output_format is not None and format_changed:
        operations.append("format")

    applied = bool(operations)
    crop_applied = applied_crop_box is not None
    final_width = image.width
    final_height = image.height

    if not operations and output_format is None:
        return _data_url_from_bytes(original_bytes, original_mime_type), {
            "applied": False,
            "mode": normalized_mode,
            "original_width": original_width,
            "original_height": original_height,
            "final_width": original_width,
            "final_height": original_height,
            "format": original_format.lower(),
            "crop_applied": False,
            "crop_box": None,
            "max_long_side_used": resize_target,
            "preserve_text_detail": preserve_text_detail,
            "operations": [],
        }

    try:
        processed_bytes = _encode_image_bytes(image, resolved_output_format, jpeg_quality)
    except Exception as exc:
        raise _preprocess_error(path, "encode", exc)

    processed_mime_type = _mime_type_for_output_format(resolved_output_format)
    return _data_url_from_bytes(processed_bytes, processed_mime_type), {
        "applied": applied,
        "mode": normalized_mode,
        "original_width": original_width,
        "original_height": original_height,
        "final_width": final_width,
        "final_height": final_height,
        "format": resolved_output_format.lower(),
        "crop_applied": crop_applied,
        "crop_box": applied_crop_box,
        "max_long_side_used": resize_target,
        "preserve_text_detail": preserve_text_detail,
        "operations": operations,
        "resize_applied": resize_applied,
        "jpeg_quality": jpeg_quality if resolved_output_format == "JPEG" else None,
    }


def _apply_conservative_vision_cap(
    model: str,
    preprocess_mode: str,
    max_long_side: int | None,
    preserve_text_detail: bool,
) -> dict[str, Any]:
    requested_target = _resolve_resize_target(
        preprocess_mode=preprocess_mode,
        max_long_side=max_long_side,
        preserve_text_detail=preserve_text_detail,
    )
    conservative_cap = CONSERVATIVE_MODEL_MAX_LONG_SIDE.get(model)
    effective_target = requested_target
    conservative_cap_applied = False

    if (
        max_long_side is None
        and requested_target is not None
        and conservative_cap is not None
        and requested_target > conservative_cap
    ):
        effective_target = conservative_cap
        conservative_cap_applied = True

    return {
        "requested_preprocess_mode": preprocess_mode,
        "requested_max_long_side": max_long_side,
        "requested_resize_target": requested_target,
        "effective_initial_max_long_side": effective_target,
        "conservative_model_max_long_side": conservative_cap,
        "conservative_cap_applied": conservative_cap_applied,
        "retry_downscale_targets": list(RETRY_DOWNSCALE_LONG_SIDES),
    }


def _is_retryable_vision_error(exc: Exception) -> bool:
    message = str(exc).lower()
    if "status 400" not in message:
        return False

    return any(fragment in message for fragment in RETRYABLE_CONTEXT_ERROR_FRAGMENTS) or any(
        fragment in message for fragment in RETRYABLE_CRASH_ERROR_FRAGMENTS
    )


def _should_retry_with_target(
    preprocessing_metadata: list[dict[str, Any]],
    next_target: int,
) -> bool:
    for metadata in preprocessing_metadata:
        final_width = metadata.get("final_width")
        final_height = metadata.get("final_height")
        if isinstance(final_width, int) and isinstance(final_height, int):
            if max(final_width, final_height) > next_target:
                return True
    return False


def _build_vision_user_content(
    prompt: str,
    resolved_paths: list[str],
    *,
    detail: str,
    preprocess_mode: str,
    max_long_side: int | None,
    preserve_text_detail: bool,
    crop_box: dict[str, Any] | None,
    output_format: str | None,
    jpeg_quality: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    preprocessing_metadata: list[dict[str, Any]] = []

    for resolved_path in resolved_paths:
        data_url, metadata = _preprocess_image(
            image_path=resolved_path,
            preprocess_mode=preprocess_mode,
            max_long_side=max_long_side,
            preserve_text_detail=preserve_text_detail,
            crop_box=crop_box,
            output_format=output_format,
            jpeg_quality=jpeg_quality,
        )
        preprocessing_metadata.append(metadata)

        image_url: dict[str, Any] = {"url": data_url}
        if detail:
            image_url["detail"] = detail

        user_content.append(
            {
                "type": "image_url",
                "image_url": image_url,
            }
        )

    return user_content, preprocessing_metadata


def _format_vision_failure(
    failure_policy: str,
    attempts: list[dict[str, Any]],
    last_error: Exception,
) -> str:
    summary_parts: list[str] = []
    for attempt in attempts:
        target = attempt.get("max_long_side")
        label = "original" if target is None else f"{target}px"
        status = attempt.get("status", "unknown")
        summary_parts.append(f"attempt {attempt.get('attempt', '?')} ({label}) {status}")

    summary = "; ".join(summary_parts)
    return (
        f"LM Studio vision request failed after {len(attempts)} attempt(s) "
        f"with failure_policy='{failure_policy}'. Last error: {last_error}. "
        f"Attempt summary: {summary}"
    )


def _clip_text(text: str, limit: int) -> str:
    normalized = text.strip()
    if len(normalized) <= limit:
        return normalized
    return normalized[:limit].rstrip() + "\n...[truncated]"


def _build_analysis_prompt(question: str, ocr_text: str, response_mode: str) -> str:
    clipped_ocr = _clip_text(ocr_text, 4000) if ocr_text.strip() else "(no OCR text extracted)"
    if response_mode == "json":
        return (
            "Analyze this screenshot and answer using short factual phrases only. "
            "Use both the image and the OCR text. OCR may contain mistakes, so correct it from the image. "
            "Do not explain your reasoning. Do not include markdown. "
            "For notable_text, include only actual visible words or short phrases from the screenshot. "
            "Do not mention OCR quality there; if nothing reliable is readable, use an empty list.\n\n"
            f"User question:\n{question.strip()}\n\n"
            f"OCR text:\n{clipped_ocr}"
        )

    return (
        "Analyze this screenshot and answer in exactly these five lines:\n"
        "Main content: <short factual summary>\n"
        "UI context: <short factual summary>\n"
        "Notable text: <comma-separated visible words or phrases, or (none)>\n"
        "Overlays: <comma-separated overlays/chrome/sidebars, or (none)>\n"
        "Confidence: <low|medium|high>\n\n"
        "Rules:\n"
        "- Keep each line short and factual.\n"
        "- Use both the image and OCR text, but trust the image over OCR.\n"
        "- Do not mention OCR quality.\n"
        "- Do not add bullets, markdown, or extra sections.\n\n"
        f"User question:\n{question.strip()}\n\n"
        f"OCR text:\n{clipped_ocr}"
    )


def _build_crop_prompt(question: str, ocr_text: str, crop_label: str) -> str:
    clipped_ocr = _clip_text(ocr_text, 2500) if ocr_text.strip() else "(no OCR text extracted)"
    return (
        f"Focus only on the {crop_label} region of this screenshot. "
        "Return short factual phrases only about what is visible there. "
        "Mention readable text, UI, browser content, slides, or diagrams. "
        "If the OCR text disagrees with the image, trust the image. Do not include markdown.\n\n"
        f"User question:\n{question.strip()}\n\n"
        f"Full-image OCR text for reference:\n{clipped_ocr}"
    )


def _build_synthesis_prompt(
    question: str,
    ocr_text: str,
    full_image_text: str | None,
    crop_analyses: list[dict[str, Any]],
    response_mode: str,
) -> str:
    crop_sections: list[str] = []
    for crop in crop_analyses:
        crop_sections.append(
            f"{crop['label']}:\n{crop.get('text', '').strip() or '(no analysis text)'}"
        )

    full_section = full_image_text.strip() if full_image_text and full_image_text.strip() else "(no full-image analysis)"
    crops_section = "\n\n".join(crop_sections) if crop_sections else "(no crop analyses)"
    clipped_ocr = _clip_text(ocr_text, 4000) if ocr_text.strip() else "(no OCR text extracted)"
    if response_mode == "json":
        return (
            "Synthesize a short structured screenshot summary. "
            "Use the OCR text, the full-image analysis, and the crop analyses. "
            "Resolve conflicts in favor of the visual evidence. Do not explain your reasoning.\n\n"
            f"User question:\n{question.strip()}\n\n"
            f"OCR text:\n{clipped_ocr}\n\n"
            f"Full-image analysis:\n{full_section}\n\n"
            f"Crop analyses:\n{crops_section}"
        )

    return (
        "Synthesize the screenshot findings into exactly these five lines:\n"
        "Main content: <short factual summary>\n"
        "UI context: <short factual summary>\n"
        "Notable text: <comma-separated visible words or phrases, or (none)>\n"
        "Overlays: <comma-separated overlays/chrome/sidebars, or (none)>\n"
        "Confidence: <low|medium|high>\n\n"
        "Rules:\n"
        "- Keep each line short and factual.\n"
        "- Resolve conflicts in favor of the visual evidence.\n"
        "- Do not mention OCR quality.\n"
        "- Do not add bullets, markdown, or extra sections.\n\n"
        f"User question:\n{question.strip()}\n\n"
        f"OCR text:\n{clipped_ocr}\n\n"
        f"Full-image analysis:\n{full_section}\n\n"
        f"Crop analyses:\n{crops_section}"
    )


def _crop_boxes_2x2(image_size: tuple[int, int]) -> list[dict[str, Any]]:
    width, height = image_size
    mid_x = width // 2
    mid_y = height // 2
    return [
        {"label": "top-left", "crop_box": {"x": 0, "y": 0, "width": mid_x, "height": mid_y}},
        {
            "label": "top-right",
            "crop_box": {"x": mid_x, "y": 0, "width": width - mid_x, "height": mid_y},
        },
        {
            "label": "bottom-left",
            "crop_box": {"x": 0, "y": mid_y, "width": mid_x, "height": height - mid_y},
        },
        {
            "label": "bottom-right",
            "crop_box": {"x": mid_x, "y": mid_y, "width": width - mid_x, "height": height - mid_y},
        },
    ]


async def _capture_backend_health() -> dict[str, Any] | None:
    try:
        return await health()
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _format_structured_screenshot_summary(data: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"Main content: {data.get('main_content', '').strip() or '(unknown)'}",
            "UI context: " + (", ".join(data.get("ui_context", [])) or "(none)"),
            "Notable text: " + (", ".join(data.get("notable_text", [])) or "(none)"),
            "Overlays: " + (", ".join(data.get("overlays", [])) or "(none)"),
            f"Confidence: {data.get('confidence', 'unknown')}",
        ]
    )


def _sanitize_structured_screenshot_summary(data: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(data, dict):
        return None

    def _clean_list(values: Any, *, strip_generic_notable: bool = False) -> list[str]:
        cleaned: list[str] = []
        if not isinstance(values, list):
            return cleaned
        for value in values:
            if not isinstance(value, str):
                continue
            item = value.strip()
            if not item:
                continue
            lowered = item.lower()
            if strip_generic_notable and any(fragment in lowered for fragment in GENERIC_NOTABLE_TEXT_FRAGMENTS):
                continue
            if item not in cleaned:
                cleaned.append(item)
        return cleaned

    confidence = data.get("confidence")
    if confidence not in {"low", "medium", "high"}:
        confidence = "medium"

    return {
        "main_content": str(data.get("main_content", "")).strip(),
        "ui_context": _clean_list(data.get("ui_context")),
        "notable_text": _clean_list(data.get("notable_text"), strip_generic_notable=True),
        "overlays": _clean_list(data.get("overlays")),
        "confidence": confidence,
    }


def _tesseract_executable() -> str:
    configured = os.getenv("TESSERACT_CMD", "").strip()
    if configured:
        return configured

    resolved = shutil.which("tesseract")
    if resolved:
        return resolved

    raise RuntimeError("Tesseract executable not found in PATH. Install Tesseract or set TESSERACT_CMD.")


def _parse_tesseract_tsv(tsv_text: str) -> dict[str, Any]:
    reader = csv.DictReader(io.StringIO(tsv_text), delimiter="\t")
    words: list[dict[str, Any]] = []
    confidences: list[float] = []

    for row in reader:
        text = (row.get("text") or "").strip()
        conf_raw = (row.get("conf") or "").strip()
        confidence: float | None = None
        if conf_raw:
            try:
                confidence = float(conf_raw)
            except ValueError:
                confidence = None

        if confidence is not None and confidence >= 0:
            confidences.append(confidence)

        if not text:
            continue

        try:
            words.append(
                {
                    "text": text,
                    "confidence": confidence,
                    "left": int(row["left"]),
                    "top": int(row["top"]),
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                    "line_num": int(row["line_num"]),
                    "word_num": int(row["word_num"]),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue

    mean_confidence = sum(confidences) / len(confidences) if confidences else None
    return {
        "words": words,
        "mean_confidence": mean_confidence,
    }


def _run_tesseract_stdout(
    image_path: Path,
    *,
    lang: str,
    psm: int,
    oem: int | None,
    timeout_seconds: int,
    tsv: bool,
) -> dict[str, Any]:
    command = [_tesseract_executable(), str(image_path), "stdout", "-l", lang, "--psm", str(psm)]
    if oem is not None:
        command.extend(["--oem", str(oem)])
    if tsv:
        command.append("tsv")

    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_seconds,
        check=False,
    )
    stderr = completed.stderr.strip()
    if completed.returncode != 0:
        detail = f": {stderr}" if stderr else ""
        raise RuntimeError(
            f"Tesseract OCR failed with exit code {completed.returncode}{detail}"
        )

    return {
        "stdout": completed.stdout,
        "stderr": stderr,
        "command": command,
    }


def _maybe_add(messages: list[dict[str, Any]], role: str, content: str | None) -> None:
    if content and content.strip():
        messages.append({"role": role, "content": content.strip()})


@mcp.tool()
async def health() -> dict[str, Any]:
    """Check whether LM Studio's native and OpenAI-compatible APIs are reachable."""
    native_ok = False
    openai_ok = False
    native_error = None
    openai_error = None

    try:
        await _get_json(f"{_native_api_base()}/models")
        native_ok = True
    except Exception as exc:
        native_error = str(exc)

    try:
        await _get_json(f"{_openai_api_base()}/models")
        openai_ok = True
    except Exception as exc:
        openai_error = str(exc)

    return {
        "ok": native_ok or openai_ok,
        "native_api_ok": native_ok,
        "openai_api_ok": openai_ok,
        "base_url": _base_url(),
        "native_error": native_error,
        "openai_error": openai_error,
    }


@mcp.tool()
async def list_models() -> dict[str, Any]:
    """List models known to LM Studio via the native API."""
    return await _get_json(f"{_native_api_base()}/models")


@mcp.tool()
async def list_openai_models() -> dict[str, Any]:
    """List models from LM Studio's OpenAI-compatible /v1/models endpoint."""
    return await _get_json(f"{_openai_api_base()}/models")


@mcp.tool()
async def load_model(
    model: str,
    context_length: int | None = None,
    flash_attention: bool | None = None,
    offload_kv_cache_to_gpu: bool | None = None,
    eval_batch_size: int | None = None,
    echo_load_config: bool = True,
) -> dict[str, Any]:
    """Load a model into memory through LM Studio's native API."""
    payload: dict[str, Any] = {
        "model": model,
        "echo_load_config": echo_load_config,
    }
    if context_length is not None:
        payload["context_length"] = context_length
    if flash_attention is not None:
        payload["flash_attention"] = flash_attention
    if offload_kv_cache_to_gpu is not None:
        payload["offload_kv_cache_to_gpu"] = offload_kv_cache_to_gpu
    if eval_batch_size is not None:
        payload["eval_batch_size"] = eval_batch_size

    return await _post_json(f"{_native_api_base()}/models/load", payload)


@mcp.tool()
async def unload_model(instance_id: str) -> dict[str, Any]:
    """Unload a loaded LM Studio model instance from memory."""
    return await _post_json(
        f"{_native_api_base()}/models/unload",
        {"instance_id": instance_id},
    )


@mcp.tool()
async def download_model(model: str, quantization: str | None = None) -> dict[str, Any]:
    """Download a model through LM Studio's native API."""
    payload: dict[str, Any] = {"model": model}
    if quantization:
        payload["quantization"] = quantization

    return await _post_json(f"{_native_api_base()}/models/download", payload)


@mcp.tool()
async def get_download_status(job_id: str) -> dict[str, Any]:
    """Fetch the status of an LM Studio model download job."""
    return await _get_json(f"{_native_api_base()}/models/download/status/{job_id}")


@mcp.tool()
async def chat_text(
    prompt: str,
    model: str | None = None,
    system_prompt: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 800,
    response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Send a text-only chat completion request through LM Studio."""
    chosen_model, model_resolution = await _resolve_chat_model(
        model,
        require_vision=False,
    )

    messages: list[dict[str, Any]] = []
    _maybe_add(messages, "system", system_prompt)
    _maybe_add(messages, "user", prompt)

    payload = {
        "model": chosen_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format is not None:
        payload["response_format"] = response_format

    raw = await _post_json(f"{_openai_api_base()}/chat/completions", payload)
    text = _extract_assistant_text(raw)
    return {
        "model": chosen_model,
        "model_resolution": model_resolution,
        "text": text,
        "json": _extract_json_object(text),
        "raw": raw,
    }


@mcp.tool()
async def vision_chat(
    prompt: str,
    image_paths: list[str],
    model: str | None = None,
    system_prompt: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 800,
    detail: str = "auto",
    preprocess_mode: str = "auto",
    max_long_side: int | None = None,
    preserve_text_detail: bool = False,
    crop_box: dict[str, Any] | None = None,
    output_format: str | None = None,
    jpeg_quality: int = 90,
    failure_policy: str = "retry_downscale",
    response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Send a multimodal prompt with one or more local images through LM Studio."""
    if not image_paths:
        raise ValueError("image_paths must contain at least one file path.")

    normalized_preprocess_mode = _normalize_preprocess_mode(preprocess_mode)
    normalized_failure_policy = _normalize_failure_policy(failure_policy)
    chosen_model, model_resolution = await _resolve_chat_model(
        model,
        require_vision=True,
    )
    resolved_paths = [str(_path_from_image_path(image_path)) for image_path in image_paths]
    vision_policy = _apply_conservative_vision_cap(
        chosen_model,
        normalized_preprocess_mode,
        max_long_side,
        preserve_text_detail,
    )

    attempt_targets: list[int | None] = [vision_policy["effective_initial_max_long_side"]]
    if normalized_failure_policy == "retry_downscale":
        initial_target = vision_policy["effective_initial_max_long_side"]
        for retry_target in RETRY_DOWNSCALE_LONG_SIDES:
            if initial_target is None or retry_target < initial_target:
                attempt_targets.append(retry_target)

    deduped_targets: list[int | None] = []
    for target in attempt_targets:
        if target not in deduped_targets:
            deduped_targets.append(target)

    attempts: list[dict[str, Any]] = []
    last_error: Exception | None = None
    raw: dict[str, Any] | None = None
    preprocessing_metadata: list[dict[str, Any]] = []

    for attempt_number, attempt_target in enumerate(deduped_targets, start=1):
        if attempt_number > 1 and attempt_target is not None:
            previous_preprocessing = attempts[-1].get("preprocessing")
            if isinstance(previous_preprocessing, list) and not _should_retry_with_target(
                previous_preprocessing,
                attempt_target,
            ):
                break

        user_content, attempt_preprocessing = _build_vision_user_content(
            prompt,
            resolved_paths,
            detail=detail,
            preprocess_mode=normalized_preprocess_mode,
            max_long_side=attempt_target,
            preserve_text_detail=preserve_text_detail,
            crop_box=crop_box,
            output_format=output_format,
            jpeg_quality=jpeg_quality,
        )

        messages: list[dict[str, Any]] = []
        _maybe_add(messages, "system", system_prompt)
        messages.append({"role": "user", "content": user_content})

        payload = {
            "model": chosen_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        attempt_record: dict[str, Any] = {
            "attempt": attempt_number,
            "max_long_side": attempt_target,
            "status": "pending",
            "preprocessing": attempt_preprocessing,
        }

        try:
            raw = await _post_json(f"{_openai_api_base()}/chat/completions", payload)
            attempt_record["status"] = "succeeded"
            attempt_record["retryable_error"] = False
            attempts.append(attempt_record)
            preprocessing_metadata = attempt_preprocessing
            break
        except Exception as exc:
            retryable_error = normalized_failure_policy == "retry_downscale" and _is_retryable_vision_error(exc)
            attempt_record["status"] = "failed"
            attempt_record["retryable_error"] = retryable_error
            attempt_record["error"] = str(exc)
            attempts.append(attempt_record)
            last_error = exc

            if not retryable_error:
                raise RuntimeError(
                    _format_vision_failure(normalized_failure_policy, attempts, exc)
                ) from exc

    if raw is None:
        assert last_error is not None
        raise RuntimeError(_format_vision_failure(normalized_failure_policy, attempts, last_error)) from last_error

    successful_attempt = next(
        (attempt["attempt"] for attempt in attempts if attempt.get("status") == "succeeded"),
        None,
    )
    return {
        "model": chosen_model,
        "model_resolution": model_resolution,
        "image_paths": resolved_paths,
        "preprocessing": preprocessing_metadata,
        "failure_policy": normalized_failure_policy,
        "successful_attempt": successful_attempt,
        "attempts": attempts,
        "vision_policy": vision_policy,
        "text": _extract_assistant_text(raw),
        "json": _extract_json_object(_extract_assistant_text(raw)),
        "raw": raw,
    }


@mcp.tool()
async def inspect_screenshot(
    image_path: str,
    question: str = (
        "Describe what is shown and call out any visible errors, warnings, "
        "or suspicious UI states."
    ),
    model: str | None = None,
    preprocess_mode: str = "auto",
    max_long_side: int | None = None,
    preserve_text_detail: bool = False,
    crop_box: dict[str, Any] | None = None,
    output_format: str | None = None,
    jpeg_quality: int = 90,
    failure_policy: str = "retry_downscale",
) -> dict[str, Any]:
    """Analyze a single screenshot with a concise debugging-oriented system prompt."""
    return await vision_chat(
        prompt=question,
        image_paths=[image_path],
        model=model,
        system_prompt=(
            "You are assisting a software engineer. "
            "Focus on visible UI elements, errors, warnings, logs, stack traces, "
            "misalignments, missing states, and likely next debugging steps. "
            "Be precise and concise."
        ),
        temperature=0.0,
        max_tokens=900,
        preprocess_mode=preprocess_mode,
        max_long_side=max_long_side,
        preserve_text_detail=preserve_text_detail,
        crop_box=crop_box,
        output_format=output_format,
        jpeg_quality=jpeg_quality,
        failure_policy=failure_policy,
    )


@mcp.tool()
async def ocr_image(
    image_path: str,
    lang: str = "eng",
    preprocess_mode: str = "ocr",
    max_long_side: int | None = None,
    preserve_text_detail: bool = True,
    crop_box: dict[str, Any] | None = None,
    output_format: str | None = None,
    jpeg_quality: int = 90,
    psm: int = 6,
    oem: int | None = None,
    timeout_seconds: int = 30,
    include_words: bool = True,
) -> dict[str, Any]:
    """Run local OCR on an image with Tesseract after optional preprocessing."""
    normalized_preprocess_mode = _normalize_preprocess_mode(preprocess_mode)
    resolved_lang = lang.strip()
    if not resolved_lang:
        raise ValueError("lang must be a non-empty Tesseract language string.")
    if not 0 <= psm <= 13:
        raise ValueError("psm must be between 0 and 13.")
    if oem is not None and not 0 <= oem <= 3:
        raise ValueError("oem must be between 0 and 3 when provided.")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be a positive integer.")

    resolved_path = str(_path_from_image_path(image_path))
    data_url, preprocessing = _preprocess_image(
        image_path=resolved_path,
        preprocess_mode=normalized_preprocess_mode,
        max_long_side=max_long_side,
        preserve_text_detail=preserve_text_detail,
        crop_box=crop_box,
        output_format=output_format,
        jpeg_quality=jpeg_quality,
    )
    image_bytes = _bytes_from_data_url(data_url)
    image_suffix = ".jpg" if preprocessing["format"] == "jpeg" else ".png"

    with tempfile.TemporaryDirectory(prefix="lmstudio-ocr-") as tmpdir:
        temp_image_path = Path(tmpdir) / f"ocr-input{image_suffix}"
        temp_image_path.write_bytes(image_bytes)

        text_result = await asyncio.to_thread(
            _run_tesseract_stdout,
            temp_image_path,
            lang=resolved_lang,
            psm=psm,
            oem=oem,
            timeout_seconds=timeout_seconds,
            tsv=False,
        )

        words: list[dict[str, Any]] = []
        mean_confidence: float | None = None
        warnings: list[str] = []
        if text_result["stderr"]:
            warnings.append(text_result["stderr"])

        if include_words:
            tsv_result = await asyncio.to_thread(
                _run_tesseract_stdout,
                temp_image_path,
                lang=resolved_lang,
                psm=psm,
                oem=oem,
                timeout_seconds=timeout_seconds,
                tsv=True,
            )
            if tsv_result["stderr"]:
                warnings.append(tsv_result["stderr"])
            parsed_tsv = _parse_tesseract_tsv(tsv_result["stdout"])
            words = parsed_tsv["words"]
            mean_confidence = parsed_tsv["mean_confidence"]

    return {
        "engine": "tesseract",
        "image_path": resolved_path,
        "lang": resolved_lang,
        "psm": psm,
        "oem": oem,
        "text": text_result["stdout"].strip(),
        "preprocessing": preprocessing,
        "mean_confidence": mean_confidence,
        "words": words,
        "warnings": warnings,
    }


@mcp.tool()
async def analyze_screenshot(
    image_path: str,
    question: str = "What is shown on this screenshot?",
    profile: str = "balanced",
    response_mode: str = "template",
    model: str | None = None,
    ocr_lang: str = "eng",
    detail: str = "auto",
    max_tokens: int = 900,
) -> dict[str, Any]:
    """Analyze a screenshot with OCR-first routing, vision retries, and crop follow-ups."""
    normalized_profile = _normalize_analysis_profile(profile)
    normalized_response_mode = _normalize_analysis_response_mode(response_mode)
    settings = ANALYSIS_PROFILE_SETTINGS[normalized_profile]
    resolved_path = str(_path_from_image_path(image_path))

    ocr_result = await ocr_image(
        image_path=resolved_path,
        lang=ocr_lang,
        preprocess_mode="ocr",
        preserve_text_detail=True,
        include_words=False,
    )
    ocr_text = ocr_result.get("text", "")

    full_image_result: dict[str, Any] | None = None
    full_image_error: str | None = None
    full_image_structured: dict[str, Any] | None = None
    try:
        full_image_result = await vision_chat(
            prompt=_build_analysis_prompt(question, ocr_text, normalized_response_mode),
            image_paths=[resolved_path],
            model=model,
            system_prompt=(
                "You analyze screenshots from online courses. "
                "Identify what is on screen, including slides, browser pages, demos, apps, UI state, "
                "visible text, diagrams, and likely context. "
                "Prefer concise, mostly-right scene understanding over exhaustive detail."
            ),
            temperature=0.0,
            max_tokens=max_tokens,
            detail=detail,
            preprocess_mode=settings["vision_preprocess_mode"],
            max_long_side=settings["vision_max_long_side"],
            preserve_text_detail=settings["vision_preserve_text_detail"],
            failure_policy="retry_downscale",
            response_format=(
                SCREENSHOT_ANALYSIS_RESPONSE_FORMAT
                if normalized_response_mode == "json"
                else None
            ),
        )
        if normalized_response_mode == "json":
            full_image_structured = _sanitize_structured_screenshot_summary(full_image_result.get("json"))
    except Exception as exc:
        full_image_error = str(exc)

    crop_analyses: list[dict[str, Any]] = []
    crop_errors: list[dict[str, Any]] = []
    should_run_crops = (
        settings["run_crop_followups"] == "always"
        or (settings["run_crop_followups"] == "on_failure" and full_image_result is None)
    )
    if should_run_crops:
        with Image.open(resolved_path) as opened_image:
            crop_specs = _crop_boxes_2x2(opened_image.size)

        for crop_spec in crop_specs:
            try:
                crop_result = await vision_chat(
                prompt=_build_crop_prompt(question, ocr_text, crop_spec["label"]),
                    image_paths=[resolved_path],
                    model=model,
                    system_prompt=(
                        "You are analyzing one region of a screenshot from an online course. "
                        "Stay local to the visible crop and describe exactly what is there."
                    ),
                    temperature=0.0,
                    max_tokens=500,
                    detail=detail,
                    preprocess_mode="off",
                    max_long_side=1024,
                    preserve_text_detail=True,
                    crop_box=crop_spec["crop_box"],
                    failure_policy="retry_downscale",
                )
                crop_analyses.append(
                    {
                        "label": crop_spec["label"],
                        "crop_box": crop_spec["crop_box"],
                        "text": crop_result.get("text", ""),
                        "result": crop_result,
                    }
                )
            except Exception as exc:
                crop_errors.append(
                    {
                        "label": crop_spec["label"],
                        "crop_box": crop_spec["crop_box"],
                        "error": str(exc),
                    }
                )

    backend_health: dict[str, Any] | None = None
    if full_image_result is None and not crop_analyses:
        backend_health = await _capture_backend_health()

    synthesis_text: str | None = None
    synthesis_result: dict[str, Any] | None = None
    synthesis_structured: dict[str, Any] | None = None
    if crop_analyses:
        try:
            synthesis_result = await chat_text(
                prompt=_build_synthesis_prompt(
                    question,
                    ocr_text,
                    full_image_result.get("text") if full_image_result else None,
                    crop_analyses,
                    normalized_response_mode,
                ),
                system_prompt=(
                    "You are consolidating screenshot analysis results into one short structured summary. "
                    "Prefer concrete observations over speculation."
                ),
                temperature=0.0,
                max_tokens=max_tokens,
                response_format=(
                    SCREENSHOT_ANALYSIS_RESPONSE_FORMAT
                    if normalized_response_mode == "json"
                    else None
                ),
            )
            if normalized_response_mode == "json":
                synthesis_structured = _sanitize_structured_screenshot_summary(synthesis_result.get("json"))
            if synthesis_structured:
                synthesis_text = _format_structured_screenshot_summary(synthesis_structured)
            else:
                synthesis_text = synthesis_result.get("text", "").strip() or None
        except Exception:
            synthesis_text = None

    final_text: str
    analysis_mode: str
    if synthesis_text:
        final_text = synthesis_text
        analysis_mode = "ocr_plus_vision_with_crop_synthesis"
    elif full_image_structured:
        final_text = _format_structured_screenshot_summary(full_image_structured)
        analysis_mode = "ocr_plus_full_image_vision"
    elif full_image_result is not None and full_image_result.get("text", "").strip():
        final_text = full_image_result["text"].strip()
        analysis_mode = "ocr_plus_full_image_vision"
    elif crop_analyses:
        final_text = "\n\n".join(
            f"{crop['label']}: {crop.get('text', '').strip() or '(no analysis text)'}"
            for crop in crop_analyses
        )
        analysis_mode = "ocr_plus_crop_vision"
    elif backend_health and not backend_health.get("ok", False):
        final_text = (
            "LM Studio vision was unavailable, so this is an OCR-only fallback.\n\n"
            f"Extracted text:\n{ocr_text or '(no OCR text extracted)'}"
        )
        analysis_mode = "ocr_only_backend_unavailable"
    else:
        try:
            fallback_result = await chat_text(
                prompt=(
                    f"Answer the user's question using only OCR text because vision analysis did not complete.\n"
                    "Keep it short and factual.\n\n"
                    f"User question:\n{question.strip()}\n\n"
                    f"OCR text:\n{_clip_text(ocr_text, 4000) if ocr_text.strip() else '(no OCR text extracted)'}"
                ),
                system_prompt="Be explicit that this is based on OCR text only.",
                temperature=0.0,
                max_tokens=max_tokens,
            )
            final_text = fallback_result.get("text", "").strip() or (
                ocr_text or "No OCR text extracted and vision analysis did not complete."
            )
        except Exception:
            final_text = ocr_text or "No OCR text extracted and vision analysis did not complete."
        analysis_mode = "ocr_only_after_vision_failures"

    return {
        "image_path": resolved_path,
        "question": question,
        "profile": normalized_profile,
        "response_mode": normalized_response_mode,
        "analysis_mode": analysis_mode,
        "text": final_text,
        "ocr": ocr_result,
        "full_image_result": full_image_result,
        "full_image_structured": full_image_structured,
        "full_image_error": full_image_error,
        "crop_analyses": crop_analyses,
        "crop_errors": crop_errors,
        "backend_health": backend_health,
        "synthesis_result": synthesis_result,
        "synthesis_structured": synthesis_structured,
    }


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
