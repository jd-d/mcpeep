from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "artifacts" / "vision-suite"
ASSETS_DIR = OUTPUT_ROOT / "assets"
RESULTS_DIR = OUTPUT_ROOT / "results"

SOURCE_ASSETS = [
    {
        "name": "ocr_eurotext",
        "filename": "ocr_eurotext.png",
        "url": "https://raw.githubusercontent.com/tesseract-ocr/tessdoc/main/images/eurotext.png",
        "prompt": "Transcribe the visible text as faithfully as possible. Preserve line breaks where practical.",
        "detail": "high",
        "kind": "ocr",
    },
    {
        "name": "photo_bus",
        "filename": "photo_bus.jpg",
        "url": "https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/bus.jpg",
        "prompt": "Describe the image in one concise sentence. Mention the subject and major visual elements.",
        "detail": "auto",
        "kind": "photo",
    },
    {
        "name": "ui_settings",
        "filename": "ui_settings.png",
        "url": "https://raw.githubusercontent.com/lokal-profil/commons-wallpaper-gnome-extension/master/screenshots/settings.png",
        "prompt": "Describe the UI shown in this screenshot. Mention settings categories or controls if obvious.",
        "detail": "high",
        "kind": "ui",
    },
]


@dataclass
class Case:
    name: str
    image_path: str
    prompt: str
    detail: str
    preprocess_mode: str
    preserve_text_detail: bool = False
    max_long_side: int | None = None
    crop_box: dict[str, int] | None = None
    output_format: str | None = None
    jpeg_quality: int = 90


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return

    with urllib.request.urlopen(url, timeout=60) as response:
        destination.write_bytes(response.read())


def _ensure_assets() -> dict[str, Path]:
    assets: dict[str, Path] = {}
    for asset in SOURCE_ASSETS:
        destination = ASSETS_DIR / asset["filename"]
        _download(asset["url"], destination)
        assets[asset["name"]] = destination

    eurotext_large = ASSETS_DIR / "ocr_eurotext_x4.png"
    if not eurotext_large.exists():
        with Image.open(assets["ocr_eurotext"]) as image:
            image.resize((image.width * 4, image.height * 4), Image.Resampling.LANCZOS).save(eurotext_large)
    assets["ocr_eurotext_x4"] = eurotext_large

    photo_large = ASSETS_DIR / "photo_bus_x3.jpg"
    if not photo_large.exists():
        with Image.open(assets["photo_bus"]) as image:
            image.resize((image.width * 3, image.height * 3), Image.Resampling.LANCZOS).save(photo_large)
    assets["photo_bus_x3"] = photo_large

    ui_large = ASSETS_DIR / "ui_settings_x3.png"
    if not ui_large.exists():
        with Image.open(assets["ui_settings"]) as image:
            image.resize((image.width * 3, image.height * 3), Image.Resampling.LANCZOS).save(ui_large)
    assets["ui_settings_x3"] = ui_large

    return assets


def _build_cases(assets: dict[str, Path]) -> list[Case]:
    return [
        Case(
            name="ocr_off_original",
            image_path=str(assets["ocr_eurotext"]),
            prompt=SOURCE_ASSETS[0]["prompt"],
            detail="high",
            preprocess_mode="off",
        ),
        Case(
            name="ocr_auto_upscaled",
            image_path=str(assets["ocr_eurotext_x4"]),
            prompt=SOURCE_ASSETS[0]["prompt"],
            detail="high",
            preprocess_mode="auto",
        ),
        Case(
            name="ocr_mode_upscaled",
            image_path=str(assets["ocr_eurotext_x4"]),
            prompt=SOURCE_ASSETS[0]["prompt"],
            detail="high",
            preprocess_mode="ocr",
            preserve_text_detail=True,
        ),
        Case(
            name="ocr_overview_upscaled",
            image_path=str(assets["ocr_eurotext_x4"]),
            prompt=SOURCE_ASSETS[0]["prompt"],
            detail="high",
            preprocess_mode="overview",
        ),
        Case(
            name="photo_off_original",
            image_path=str(assets["photo_bus"]),
            prompt=SOURCE_ASSETS[1]["prompt"],
            detail="auto",
            preprocess_mode="off",
        ),
        Case(
            name="photo_auto_large",
            image_path=str(assets["photo_bus_x3"]),
            prompt=SOURCE_ASSETS[1]["prompt"],
            detail="auto",
            preprocess_mode="auto",
        ),
        Case(
            name="photo_overview_large",
            image_path=str(assets["photo_bus_x3"]),
            prompt=SOURCE_ASSETS[1]["prompt"],
            detail="auto",
            preprocess_mode="overview",
            output_format="jpeg",
            jpeg_quality=85,
        ),
        Case(
            name="ui_settings_off",
            image_path=str(assets["ui_settings"]),
            prompt=SOURCE_ASSETS[2]["prompt"],
            detail="high",
            preprocess_mode="off",
        ),
        Case(
            name="ui_settings_ocr",
            image_path=str(assets["ui_settings"]),
            prompt=SOURCE_ASSETS[2]["prompt"],
            detail="high",
            preprocess_mode="ocr",
            preserve_text_detail=True,
        ),
        Case(
            name="ui_large_off",
            image_path=str(assets["ui_settings_x3"]),
            prompt="Summarize the interface shown in this enlarged screenshot. Mention major panels, controls, or labels that are visible.",
            detail="high",
            preprocess_mode="off",
        ),
        Case(
            name="ui_large_auto",
            image_path=str(assets["ui_settings_x3"]),
            prompt="Summarize the interface shown in this enlarged screenshot. Mention major panels, controls, or labels that are visible.",
            detail="high",
            preprocess_mode="auto",
        ),
        Case(
            name="ui_large_overview_crop",
            image_path=str(assets["ui_settings_x3"]),
            prompt="Describe the visible settings panel in this cropped interface screenshot. Mention control labels where readable.",
            detail="high",
            preprocess_mode="overview",
            crop_box={"x": 120, "y": 120, "width": 2200, "height": 1200},
        ),
    ]


async def _run_case(session: ClientSession, case: Case, model: str | None) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "prompt": case.prompt,
        "image_paths": [case.image_path],
        "detail": case.detail,
        "preprocess_mode": case.preprocess_mode,
        "preserve_text_detail": case.preserve_text_detail,
        "jpeg_quality": case.jpeg_quality,
    }
    if model:
        arguments["model"] = model
    if case.max_long_side is not None:
        arguments["max_long_side"] = case.max_long_side
    if case.crop_box is not None:
        arguments["crop_box"] = case.crop_box
    if case.output_format is not None:
        arguments["output_format"] = case.output_format

    started = time.perf_counter()
    result = await session.call_tool("vision_chat", arguments)
    elapsed = time.perf_counter() - started

    content_text = ""
    if result.content:
        first = result.content[0]
        content_text = getattr(first, "text", "")

    return {
        "case": asdict(case),
        "elapsed_seconds": round(elapsed, 3),
        "is_error": result.isError,
        "content_text": content_text,
        "structured_content": result.structuredContent,
    }


async def _run_suite(model: str | None, limit: int | None, case_filter: str | None) -> Path:
    assets = _ensure_assets()
    cases = _build_cases(assets)
    if case_filter:
        cases = [case for case in cases if case_filter.lower() in case.name.lower()]
    if limit is not None:
        cases = cases[:limit]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    result_path = RESULTS_DIR / f"vision-suite-{timestamp}.json"

    server_params = StdioServerParameters(
        command="uv",
        args=["--directory", str(PROJECT_ROOT), "run", "server.py"],
        env={**os.environ, "LMSTUDIO_BASE_URL": os.getenv("LMSTUDIO_BASE_URL", "http://127.0.0.1:3004")},
    )

    suite_results: list[dict[str, Any]] = []
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            for case in cases:
                suite_results.append(await _run_case(session, case, model))

    payload = {
        "generated_at_utc": timestamp,
        "base_url": os.getenv("LMSTUDIO_BASE_URL", "http://127.0.0.1:3004"),
        "model": model,
        "cases_run": len(suite_results),
        "results": suite_results,
        "sources": SOURCE_ASSETS,
    }
    result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a repeatable LM Studio vision MCP benchmark suite.")
    parser.add_argument("--model", default=None, help="Optional explicit LM Studio model key.")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N cases.")
    parser.add_argument("--case-filter", default=None, help="Run only cases whose names contain this substring.")
    args = parser.parse_args()

    result_path = asyncio.run(
        _run_suite(
            model=args.model,
            limit=args.limit,
            case_filter=args.case_filter,
        )
    )
    print(result_path)


if __name__ == "__main__":
    main()
