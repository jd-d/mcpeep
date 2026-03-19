# LM Studio Local MCP Server

Standalone MCP server for LM Studio model management, text chat, OCR, and image-aware screenshot analysis.

`ocr_image` also exposes a local Tesseract OCR path for non-LLM text extraction.
`analyze_screenshot` is the higher-level OCR-first screenshot pipeline.

Vision tools support optional preprocessing controls:

- `preprocess_mode`: `off`, `auto`, `ocr`, or `overview`
- `max_long_side`
- `preserve_text_detail`
- `crop_box`
- `output_format`
- `jpeg_quality`
- `failure_policy`: `retry_downscale` (default) or `error`

Each vision response returns `preprocessing` metadata describing the applied
resize, crop, and output encoding. Responses also include `attempts`,
`successful_attempt`, and `vision_policy` metadata so callers can see whether
the server retried with a smaller image.

## Tools

- `health`
- `list_models`
- `list_openai_models`
- `load_model`
- `unload_model`
- `download_model`
- `get_download_status`
- `chat_text`
- `vision_chat`
- `inspect_screenshot`
- `ocr_image`
- `analyze_screenshot`

## Screenshot analysis flow

`analyze_screenshot` is intended for screenshots extracted from screen
recordings, online courses, browser demos, slides, and UI walkthroughs.

It always:

- runs Tesseract OCR first,
- includes OCR text in the vision prompt,
- tries a full-image LM Studio vision pass with bounded retry-downscale,
- optionally runs `2x2` crop follow-ups,
- synthesizes a final answer from OCR + full-image + crop findings.

The screenshot analysis path now returns a short stable format:

- `Main content`
- `UI context`
- `Notable text`
- `Overlays`
- `Confidence`

Default behavior prefers a strict plain-text template for better description
quality on smaller local models. Use `response_mode="json"` only when you
specifically want schema-shaped output and accept that it may be less reliable
on busier screenshots.

Profiles:

- `fast`: OCR + one conservative full-image pass
- `balanced`: OCR + full-image pass, then crops only if needed
- `max_recall`: OCR + full-image pass + crop follow-ups + synthesis

If LM Studio is unavailable, the tool still returns an OCR-only fallback instead
of failing outright.

## Local setup

```powershell
uv --directory mcp-servers/lmstudio-local sync
uv --directory mcp-servers/lmstudio-local run python -m unittest discover -s tests -q
uv --directory mcp-servers/lmstudio-local run server.py
```

`ocr_image` requires `tesseract` in `PATH` or `TESSERACT_CMD` to point at the
executable.

## Vision benchmark suite

Run the repeatable image suite against LM Studio:

```powershell
uv --directory mcp-servers/lmstudio-local run python scripts/run_vision_suite.py --model qwen/qwen3-vl-4b
```

Useful options:

- `--case-filter ocr`
- `--case-filter photo`
- `--case-filter ui_large`
- `--limit 2`

Results are written under `mcp-servers/lmstudio-local/artifacts/vision-suite/`.

### Current machine findings

Measured on March 17, 2026 against `qwen/qwen3-vl-4b` loaded with the
conservative `AUTO_LOAD_CONFIG` in `server.py`:

- `overview` mode at `1024` long-side succeeded for large OCR, photo, and
  cropped UI cases.
- `auto` (`1344`) and `ocr` (`1600`) were too aggressive for some large inputs
  on this `4 GB` GPU and caused LM Studio model crashes.
- A large uncropped UI screenshot in `off` mode exceeded the current `2048`
  context budget and was rejected before generation.

The server now applies a conservative default cap of `1024` for
`qwen/qwen3-vl-4b` when callers do not provide `max_long_side`, and
`failure_policy="retry_downscale"` will retry with `1024 -> 896 -> 768` on
retryable `400` context-overflow and model-crash responses. Use
`failure_policy="error"` when you want strict fail-fast behavior instead.

## Codex config

```toml
[mcp_servers.lmstudio_local]
command = "uv"
# Replace with the absolute path to your local checkout.
args = ["--directory", "<absolute-path-to-this-repo>", "run", "server.py"]
env = { LMSTUDIO_BASE_URL = "http://127.0.0.1:3004" }
enabled = true
```

If LM Studio authentication is enabled, also set `LMSTUDIO_API_TOKEN`.
