from __future__ import annotations

import asyncio
import base64
import importlib.util
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERVER_PATH = PROJECT_ROOT / "server.py"

_SPEC = importlib.util.spec_from_file_location("lmstudio_local_server", SERVER_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"Could not load server module from {SERVER_PATH}")
server = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(server)


def _create_image(path: Path, size: tuple[int, int], mode: str = "RGB") -> None:
    color = (32, 64, 96, 255) if "A" in mode else (32, 64, 96)
    Image.new(mode, size, color).save(path)


class HelperTests(unittest.TestCase):
    def test_extract_assistant_text_handles_string_content(self) -> None:
        response = {"choices": [{"message": {"content": "hello"}}]}
        self.assertEqual(server._extract_assistant_text(response), "hello")

    def test_extract_assistant_text_handles_structured_content(self) -> None:
        response = {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": "line one"},
                            {"type": "text", "text": "line two"},
                        ]
                    }
                }
            ]
        }
        self.assertEqual(server._extract_assistant_text(response), "line one\nline two")

    def test_to_data_url_uses_image_mime_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "sample.png"
            image_path.write_bytes(b"png-bytes")
            data_url = server._to_data_url(str(image_path))

        expected_bytes = base64.b64encode(b"png-bytes").decode("ascii")
        self.assertEqual(data_url, f"data:image/png;base64,{expected_bytes}")

    def test_base_url_defaults_to_localhost_3004(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(server._base_url(), "http://127.0.0.1:3004")

    def test_preprocess_image_auto_downscales_large_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "large.png"
            _create_image(image_path, (3200, 1600))

            data_url, metadata = server._preprocess_image(str(image_path))

        self.assertTrue(data_url.startswith("data:image/png;base64,"))
        self.assertTrue(metadata["applied"])
        self.assertIn("resize", metadata["operations"])
        self.assertEqual(metadata["original_width"], 3200)
        self.assertEqual(metadata["final_width"], 1344)
        self.assertEqual(metadata["final_height"], 672)
        self.assertEqual(metadata["max_long_side_used"], 1344)

    def test_preprocess_image_crop_box_applies_without_auto_resize(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "crop.png"
            _create_image(image_path, (1200, 800))

            _, metadata = server._preprocess_image(
                str(image_path),
                preprocess_mode="off",
                crop_box={"x": 100, "y": 200, "width": 300, "height": 250},
            )

        self.assertTrue(metadata["applied"])
        self.assertEqual(metadata["operations"], ["crop"])
        self.assertEqual(metadata["crop_box"], {"x": 100, "y": 200, "width": 300, "height": 250})
        self.assertTrue(metadata["crop_applied"])
        self.assertEqual(metadata["final_width"], 300)
        self.assertEqual(metadata["final_height"], 250)

    def test_preprocess_image_can_force_jpeg_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "alpha.png"
            _create_image(image_path, (256, 256), mode="RGBA")

            data_url, metadata = server._preprocess_image(
                str(image_path),
                preprocess_mode="off",
                output_format="jpeg",
                jpeg_quality=85,
            )

        self.assertTrue(data_url.startswith("data:image/jpeg;base64,"))
        self.assertIn("format", metadata["operations"])
        self.assertEqual(metadata["format"], "jpeg")
        self.assertEqual(metadata["jpeg_quality"], 85)

    def test_preserve_text_detail_raises_auto_target(self) -> None:
        target = server._resolve_resize_target(
            preprocess_mode="auto",
            max_long_side=None,
            preserve_text_detail=True,
        )
        self.assertEqual(target, 1600)

    def test_preserve_text_detail_does_not_change_ocr_default(self) -> None:
        target = server._resolve_resize_target(
            preprocess_mode="ocr",
            max_long_side=None,
            preserve_text_detail=True,
        )
        self.assertEqual(target, 1600)

    def test_preprocess_image_off_honors_explicit_max_long_side(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "sample.png"
            _create_image(image_path, (1800, 900))

            _, metadata = server._preprocess_image(
                str(image_path),
                preprocess_mode="off",
                max_long_side=600,
            )

        self.assertTrue(metadata["applied"])
        self.assertEqual(metadata["final_width"], 600)
        self.assertEqual(metadata["final_height"], 300)
        self.assertEqual(metadata["operations"], ["resize"])

    def test_preprocess_image_off_reports_no_preprocessing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "sample.png"
            _create_image(image_path, (1280, 720))

            _, metadata = server._preprocess_image(str(image_path), preprocess_mode="off")

        self.assertFalse(metadata["applied"])
        self.assertEqual(metadata["mode"], "off")
        self.assertEqual(metadata["final_width"], 1280)
        self.assertEqual(metadata["final_height"], 720)
        self.assertFalse(metadata["crop_applied"])

    def test_preprocess_image_rejects_out_of_bounds_crop_box(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "crop.png"
            _create_image(image_path, (100, 100))

            with self.assertRaisesRegex(RuntimeError, "crop validation"):
                server._preprocess_image(
                    str(image_path),
                    crop_box={"x": 80, "y": 80, "width": 30, "height": 30},
                )

    def test_preprocess_image_reports_corrupt_image_with_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "broken.png"
            image_path.write_bytes(b"not an image")

            with self.assertRaisesRegex(RuntimeError, re.escape(str(image_path))):
                server._preprocess_image(str(image_path))

    def test_select_best_native_model_prefers_loaded_tool_use_and_small_size(self) -> None:
        models = [
            {
                "type": "llm",
                "key": "b",
                "display_name": "B",
                "size_bytes": 900,
                "loaded_instances": [],
                "capabilities": {"trained_for_tool_use": True, "vision": True},
            },
            {
                "type": "llm",
                "key": "a",
                "display_name": "A",
                "size_bytes": 1200,
                "loaded_instances": ["a"],
                "capabilities": {"trained_for_tool_use": True, "vision": True},
            },
        ]
        selected = server._select_best_native_model(models, require_vision=True)
        self.assertEqual(selected["key"], "a")

    def test_apply_conservative_vision_cap_clamps_default_qwen_target(self) -> None:
        policy = server._apply_conservative_vision_cap(
            "qwen/qwen3-vl-4b",
            preprocess_mode="ocr",
            max_long_side=None,
            preserve_text_detail=False,
        )
        self.assertEqual(policy["requested_resize_target"], 1600)
        self.assertEqual(policy["effective_initial_max_long_side"], 1024)
        self.assertTrue(policy["conservative_cap_applied"])

    def test_parse_tesseract_tsv_extracts_words_and_confidence(self) -> None:
        parsed = server._parse_tesseract_tsv(
            "\t".join(
                [
                    "level",
                    "page_num",
                    "block_num",
                    "par_num",
                    "line_num",
                    "word_num",
                    "left",
                    "top",
                    "width",
                    "height",
                    "conf",
                    "text",
                ]
            )
            + "\n"
            + "5\t1\t1\t1\t1\t1\t10\t20\t30\t40\t95.5\tHello\n"
            + "5\t1\t1\t1\t1\t2\t50\t20\t25\t40\t88.0\tworld\n"
        )
        self.assertEqual([word["text"] for word in parsed["words"]], ["Hello", "world"])
        self.assertAlmostEqual(parsed["mean_confidence"], 91.75)

    def test_crop_boxes_2x2_cover_image(self) -> None:
        boxes = server._crop_boxes_2x2((100, 80))
        self.assertEqual([box["label"] for box in boxes], ["top-left", "top-right", "bottom-left", "bottom-right"])
        self.assertEqual(boxes[0]["crop_box"], {"x": 0, "y": 0, "width": 50, "height": 40})
        self.assertEqual(boxes[3]["crop_box"], {"x": 50, "y": 40, "width": 50, "height": 40})

    def test_extract_json_object_parses_fenced_json(self) -> None:
        parsed = server._extract_json_object(
            '```json\n{"main_content":"slide","ui_context":[],"notable_text":[],"overlays":[],"confidence":"high"}\n```'
        )
        self.assertEqual(parsed["main_content"], "slide")

    def test_format_structured_screenshot_summary_is_short_and_stable(self) -> None:
        summary = server._format_structured_screenshot_summary(
            {
                "main_content": "LibreOffice Impress title slide",
                "ui_context": ["left slide thumbnails", "right properties panel"],
                "notable_text": ["StartCodingAI", "The AI Crash Course"],
                "overlays": [],
                "confidence": "high",
            }
        )
        self.assertIn("Main content: LibreOffice Impress title slide", summary)
        self.assertIn("Overlays: (none)", summary)

    def test_sanitize_structured_screenshot_summary_strips_generic_ocr_notable_text(self) -> None:
        sanitized = server._sanitize_structured_screenshot_summary(
            {
                "main_content": "Example admin members page",
                "ui_context": ["browser tab"],
                "notable_text": [
                    "OCR text contains errors and is not reliable for content identification",
                    "Members",
                    "Example User",
                ],
                "overlays": ["Mail client window"],
                "confidence": "high",
            }
        )
        self.assertEqual(sanitized["notable_text"], ["Members", "Example User"])


class ToolLogicTests(unittest.IsolatedAsyncioTestCase):
    async def test_post_json_includes_lm_studio_error_body(self) -> None:
        class FakeAsyncClient:
            def __init__(self, *_args: object, **_kwargs: object) -> None:
                pass

            async def __aenter__(self) -> "FakeAsyncClient":
                return self

            async def __aexit__(self, _exc_type: object, _exc: object, _tb: object) -> bool:
                return False

            async def post(self, url: str, **_kwargs: object) -> object:
                request = server.httpx.Request("POST", url)
                return server.httpx.Response(
                    400,
                    request=request,
                    text='{"error":"The model has crashed without additional information."}',
                )

        with patch.object(server.httpx, "AsyncClient", FakeAsyncClient):
            with self.assertRaisesRegex(RuntimeError, "The model has crashed"):
                await server._post_json(
                    "http://127.0.0.1:3004/v1/chat/completions",
                    {"model": "qwen/qwen3-vl-4b"},
                )

    async def test_resolve_chat_model_uses_native_models_and_auto_loads(self) -> None:
        native_models = [
            {
                "type": "llm",
                "key": "qwen/qwen3-vl-4b",
                "display_name": "Qwen3 VL 4B",
                "size_bytes": 3333641502,
                "loaded_instances": [],
                "capabilities": {"vision": True, "trained_for_tool_use": True},
            },
            {
                "type": "llm",
                "key": "qwen/qwen3.5-9b",
                "display_name": "Qwen3.5 9B",
                "size_bytes": 6548927017,
                "loaded_instances": [],
                "capabilities": {"vision": True, "trained_for_tool_use": True},
            },
        ]
        with patch.object(server, "_get_native_models", new=AsyncMock(return_value=native_models)), patch.object(
            server,
            "_get_openai_model_ids",
            new=AsyncMock(return_value=[]),
        ), patch.object(server, "load_model", new=AsyncMock(return_value={"status": "loaded"})) as load_model:
            model_id, metadata = await server._resolve_chat_model(None, require_vision=True)

        self.assertEqual(model_id, "qwen/qwen3-vl-4b")
        self.assertTrue(metadata["auto_loaded"])
        load_model.assert_awaited_once_with(model="qwen/qwen3-vl-4b", **server.AUTO_LOAD_CONFIG)

    async def test_resolve_chat_model_skips_auto_load_when_native_model_is_already_loaded(self) -> None:
        native_models = [
            {
                "type": "llm",
                "key": "qwen/qwen3-vl-4b",
                "display_name": "Qwen3 VL 4B",
                "size_bytes": 3333641502,
                "loaded_instances": [{"id": "qwen/qwen3-vl-4b"}],
                "capabilities": {"vision": True, "trained_for_tool_use": True},
            }
        ]
        with patch.object(server, "_get_native_models", new=AsyncMock(return_value=native_models)), patch.object(
            server,
            "_get_openai_model_ids",
            new=AsyncMock(return_value=[]),
        ), patch.object(server, "load_model", new=AsyncMock(return_value={"status": "loaded"})) as load_model:
            model_id, metadata = await server._resolve_chat_model(None, require_vision=True)

        self.assertEqual(model_id, "qwen/qwen3-vl-4b")
        self.assertFalse(metadata["auto_loaded"])
        self.assertTrue(metadata["already_loaded"])
        load_model.assert_not_awaited()

    async def test_health_reports_both_api_states(self) -> None:
        with patch.object(server, "_get_json", new=AsyncMock(side_effect=[{"data": []}, RuntimeError("boom")])):
            result = await server.health()

        self.assertTrue(result["native_api_ok"])
        self.assertFalse(result["openai_api_ok"])
        self.assertTrue(result["ok"])
        self.assertEqual(result["base_url"], "http://127.0.0.1:3004")
        self.assertEqual(result["openai_error"], "boom")

    async def test_load_model_sends_optional_fields(self) -> None:
        post_json = AsyncMock(return_value={"status": "ok"})
        with patch.object(server, "_post_json", new=post_json):
            result = await server.load_model(
                model="test-model",
                context_length=8192,
                flash_attention=True,
                offload_kv_cache_to_gpu=False,
                eval_batch_size=512,
            )

        self.assertEqual(result, {"status": "ok"})
        post_json.assert_awaited_once_with(
            "http://127.0.0.1:3004/api/v1/models/load",
            {
                "model": "test-model",
                "echo_load_config": True,
                "context_length": 8192,
                "flash_attention": True,
                "offload_kv_cache_to_gpu": False,
                "eval_batch_size": 512,
            },
        )

    async def test_chat_text_uses_guessed_model_and_extracts_text(self) -> None:
        post_json = AsyncMock(
            return_value={"choices": [{"message": {"content": "done"}}]}
        )
        with patch.object(server, "_resolve_chat_model", new=AsyncMock(return_value=("auto-model", {"auto_loaded": True}))), patch.object(
            server,
            "_post_json",
            new=post_json,
        ):
            result = await server.chat_text("Ping", system_prompt="Be terse")

        self.assertEqual(result["model"], "auto-model")
        self.assertTrue(result["model_resolution"]["auto_loaded"])
        self.assertEqual(result["text"], "done")
        self.assertIsNone(result["json"])
        called_url, called_payload = post_json.await_args.args
        self.assertEqual(called_url, "http://127.0.0.1:3004/v1/chat/completions")
        self.assertEqual(called_payload["messages"][0], {"role": "system", "content": "Be terse"})
        self.assertEqual(called_payload["messages"][1], {"role": "user", "content": "Ping"})

    async def test_vision_chat_builds_multimodal_payload_and_metadata(self) -> None:
        post_json = AsyncMock(
            return_value={"choices": [{"message": {"content": "looks good"}}]}
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "screen.png"
            _create_image(image_path, (2400, 1200))

            with patch.object(server, "_resolve_chat_model", new=AsyncMock(return_value=("vision-model", {"auto_loaded": False}))), patch.object(
                server,
                "_post_json",
                new=post_json,
            ):
                result = await server.vision_chat(
                    prompt="Describe the screenshot",
                    image_paths=[str(image_path)],
                    system_prompt="Focus on UI issues",
                    detail="high",
                    preprocess_mode="overview",
                    max_long_side=500,
                    output_format="jpeg",
                )

        self.assertEqual(result["model"], "vision-model")
        self.assertFalse(result["model_resolution"]["auto_loaded"])
        self.assertEqual(result["text"], "looks good")
        self.assertEqual(result["image_paths"], [str(image_path.resolve())])
        self.assertEqual(result["preprocessing"][0]["final_width"], 500)
        self.assertEqual(result["preprocessing"][0]["format"], "jpeg")
        self.assertEqual(result["failure_policy"], "retry_downscale")
        self.assertEqual(result["successful_attempt"], 1)
        self.assertEqual(len(result["attempts"]), 1)
        self.assertIsNone(result["json"])

        called_url, called_payload = post_json.await_args.args
        self.assertEqual(called_url, "http://127.0.0.1:3004/v1/chat/completions")
        self.assertEqual(called_payload["messages"][0], {"role": "system", "content": "Focus on UI issues"})

        user_message = called_payload["messages"][1]
        self.assertEqual(user_message["role"], "user")
        self.assertEqual(user_message["content"][0], {"type": "text", "text": "Describe the screenshot"})
        self.assertEqual(user_message["content"][1]["type"], "image_url")
        self.assertEqual(user_message["content"][1]["image_url"]["detail"], "high")
        self.assertTrue(user_message["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    async def test_inspect_screenshot_forwards_preprocessing_args(self) -> None:
        forwarder = AsyncMock(return_value={"text": "ok"})
        with patch.object(server, "vision_chat", new=forwarder):
            await server.inspect_screenshot(
                "shot.png",
                preprocess_mode="ocr",
                max_long_side=1800,
                preserve_text_detail=True,
            )

        kwargs = forwarder.await_args.kwargs
        self.assertEqual(kwargs["image_paths"], ["shot.png"])
        self.assertEqual(kwargs["temperature"], 0.0)
        self.assertEqual(kwargs["max_tokens"], 900)
        self.assertEqual(kwargs["preprocess_mode"], "ocr")
        self.assertEqual(kwargs["max_long_side"], 1800)
        self.assertTrue(kwargs["preserve_text_detail"])
        self.assertEqual(kwargs["failure_policy"], "retry_downscale")
        self.assertIn("software engineer", kwargs["system_prompt"])

    async def test_vision_chat_retries_downscale_on_retryable_failure(self) -> None:
        first_error = RuntimeError(
            "LM Studio POST http://127.0.0.1:3004/v1/chat/completions failed with status 400: "
            '{"error":"The model has crashed without additional information."}'
        )
        post_json = AsyncMock(
            side_effect=[
                first_error,
                {"choices": [{"message": {"content": "second try"}}]},
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "screen.png"
            _create_image(image_path, (2200, 1100))

            with patch.object(
                server,
                "_resolve_chat_model",
                new=AsyncMock(return_value=("vision-model", {"auto_loaded": False})),
            ), patch.object(server, "_post_json", new=post_json):
                result = await server.vision_chat(
                    prompt="Read the screenshot",
                    image_paths=[str(image_path)],
                    preprocess_mode="off",
                )

        self.assertEqual(result["text"], "second try")
        self.assertEqual(result["successful_attempt"], 2)
        self.assertEqual(result["attempts"][0]["status"], "failed")
        self.assertTrue(result["attempts"][0]["retryable_error"])
        self.assertIsNone(result["attempts"][0]["max_long_side"])
        self.assertEqual(result["attempts"][1]["status"], "succeeded")
        self.assertEqual(result["attempts"][1]["max_long_side"], 1024)
        self.assertEqual(result["preprocessing"][0]["final_width"], 1024)

    async def test_vision_chat_strict_failure_policy_does_not_retry(self) -> None:
        post_json = AsyncMock(
            side_effect=RuntimeError(
                "LM Studio POST http://127.0.0.1:3004/v1/chat/completions failed with status 400: "
                '{"error":"context window exceeded"}'
            )
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "screen.png"
            _create_image(image_path, (2400, 1200))

            with patch.object(
                server,
                "_resolve_chat_model",
                new=AsyncMock(return_value=("vision-model", {"auto_loaded": False})),
            ), patch.object(server, "_post_json", new=post_json):
                with self.assertRaisesRegex(RuntimeError, "failure_policy='error'"):
                    await server.vision_chat(
                        prompt="Read the screenshot",
                        image_paths=[str(image_path)],
                        failure_policy="error",
                    )

        self.assertEqual(post_json.await_count, 1)

    async def test_ocr_image_returns_text_words_and_preprocessing(self) -> None:
        async def fake_to_thread(func: object, *args: object, **kwargs: object) -> object:
            return func(*args, **kwargs)

        run_tesseract = unittest.mock.Mock(
            side_effect=[
                {"stdout": "Hello world\n", "stderr": "", "command": ["tesseract"]},
                {
                    "stdout": (
                        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\t"
                        "top\twidth\theight\tconf\ttext\n"
                        "5\t1\t1\t1\t1\t1\t10\t20\t30\t20\t93.0\tHello\n"
                        "5\t1\t1\t1\t1\t2\t45\t20\t40\t20\t89.0\tworld\n"
                    ),
                    "stderr": "",
                    "command": ["tesseract", "tsv"],
                },
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "ocr.png"
            _create_image(image_path, (1200, 600))

            with patch.object(server, "_run_tesseract_stdout", new=run_tesseract), patch.object(
                server.asyncio,
                "to_thread",
                new=fake_to_thread,
            ):
                result = await server.ocr_image(
                    str(image_path),
                    lang="eng",
                    preprocess_mode="ocr",
                    max_long_side=800,
                )

        self.assertEqual(result["engine"], "tesseract")
        self.assertEqual(result["lang"], "eng")
        self.assertEqual(result["text"], "Hello world")
        self.assertEqual([word["text"] for word in result["words"]], ["Hello", "world"])
        self.assertAlmostEqual(result["mean_confidence"], 91.0)
        self.assertEqual(result["preprocessing"]["final_width"], 800)
        self.assertEqual(run_tesseract.call_count, 2)

    async def test_analyze_screenshot_balanced_uses_full_image_when_it_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "screen.png"
            _create_image(image_path, (1400, 900))

            with patch.object(server, "ocr_image", new=AsyncMock(return_value={"text": "Slide title", "preprocessing": {}})), patch.object(
                server,
                "vision_chat",
                new=AsyncMock(
                    return_value={
                        "text": (
                            "Main content: Course slide\n"
                            "UI context: editor window\n"
                            "Notable text: Slide title\n"
                            "Overlays: (none)\n"
                            "Confidence: high"
                        ),
                        "json": None,
                    }
                ),
            ) as vision_chat, patch.object(server, "chat_text", new=AsyncMock()) as chat_text:
                result = await server.analyze_screenshot(str(image_path), question="What is this?")

        self.assertEqual(result["analysis_mode"], "ocr_plus_full_image_vision")
        self.assertIn("Main content: Course slide", result["text"])
        self.assertEqual(result["response_mode"], "template")
        self.assertIsNone(result["full_image_structured"])
        self.assertEqual(len(result["crop_analyses"]), 0)
        self.assertEqual(vision_chat.await_count, 1)
        chat_text.assert_not_awaited()

    async def test_analyze_screenshot_json_mode_formats_structured_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "screen.png"
            _create_image(image_path, (1400, 900))

            with patch.object(server, "ocr_image", new=AsyncMock(return_value={"text": "Slide title", "preprocessing": {}})), patch.object(
                server,
                "vision_chat",
                new=AsyncMock(
                    return_value={
                        "text": '{"main_content":"Course slide","ui_context":["editor window"],"notable_text":["Slide title"],"overlays":[],"confidence":"high"}',
                        "json": {
                            "main_content": "Course slide",
                            "ui_context": ["editor window"],
                            "notable_text": ["Slide title"],
                            "overlays": [],
                            "confidence": "high",
                        },
                    }
                ),
            ):
                result = await server.analyze_screenshot(
                    str(image_path),
                    question="What is this?",
                    response_mode="json",
                )

        self.assertEqual(result["response_mode"], "json")
        self.assertIn("Main content: Course slide", result["text"])
        self.assertEqual(result["full_image_structured"]["confidence"], "high")

    async def test_analyze_screenshot_uses_crops_and_synthesis_after_full_image_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "screen.png"
            _create_image(image_path, (1400, 900))

            vision_chat = AsyncMock(
                side_effect=[
                    RuntimeError("context window exceeded"),
                    {"text": "Top left shows a title slide."},
                    {"text": "Top right shows browser navigation."},
                    {"text": "Bottom left shows code."},
                    {"text": "Bottom right shows notes."},
                ]
            )
            with patch.object(server, "ocr_image", new=AsyncMock(return_value={"text": "Course notes", "preprocessing": {}})), patch.object(
                server,
                "vision_chat",
                new=vision_chat,
            ), patch.object(
                server,
                "chat_text",
                new=AsyncMock(return_value={"text": "The screenshot shows a course slide and supporting browser content."}),
            ) as chat_text:
                result = await server.analyze_screenshot(
                    str(image_path),
                    question="What is on screen?",
                    profile="balanced",
                )

        self.assertEqual(result["analysis_mode"], "ocr_plus_vision_with_crop_synthesis")
        self.assertEqual(result["text"], "The screenshot shows a course slide and supporting browser content.")
        self.assertEqual(len(result["crop_analyses"]), 4)
        self.assertEqual(vision_chat.await_count, 5)
        chat_text.assert_awaited_once()

    async def test_analyze_screenshot_returns_ocr_only_when_backend_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "screen.png"
            _create_image(image_path, (1400, 900))

            with patch.object(server, "ocr_image", new=AsyncMock(return_value={"text": "Only OCR text", "preprocessing": {}})), patch.object(
                server,
                "vision_chat",
                new=AsyncMock(side_effect=RuntimeError("connection refused")),
            ), patch.object(
                server,
                "_capture_backend_health",
                new=AsyncMock(return_value={"ok": False, "native_api_ok": False, "openai_api_ok": False}),
            ), patch.object(server, "chat_text", new=AsyncMock()) as chat_text:
                result = await server.analyze_screenshot(
                    str(image_path),
                    question="What is on screen?",
                    profile="balanced",
                )

        self.assertEqual(result["analysis_mode"], "ocr_only_backend_unavailable")
        self.assertIn("OCR-only fallback", result["text"])
        chat_text.assert_not_awaited()


class MCPLaunchTests(unittest.TestCase):
    def test_server_exposes_expected_tools_over_stdio(self) -> None:
        async def run_test() -> None:
            server_params = StdioServerParameters(
                command="uv",
                args=["--directory", str(PROJECT_ROOT), "run", "server.py"],
                env={
                    **os.environ,
                    "LMSTUDIO_BASE_URL": "http://127.0.0.1:3004",
                },
            )

            async with stdio_client(server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    tools = await session.list_tools()

            tool_names = sorted(tool.name for tool in tools.tools)
            self.assertEqual(
                tool_names,
                [
                    "analyze_screenshot",
                    "chat_text",
                    "download_model",
                    "get_download_status",
                    "health",
                    "inspect_screenshot",
                    "list_models",
                    "list_openai_models",
                    "load_model",
                    "ocr_image",
                    "unload_model",
                    "vision_chat",
                ],
            )

        asyncio.run(run_test())


if __name__ == "__main__":
    unittest.main()
