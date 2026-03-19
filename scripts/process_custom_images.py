from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]


def _expand_image_path(value: str) -> Path:
    return Path(os.path.expandvars(value)).expanduser()


def _parse_image_paths() -> list[Path]:
    parser = argparse.ArgumentParser(
        description="Process one or more image paths with the LM Studio vision tool."
    )
    parser.add_argument(
        "image_paths",
        nargs="+",
        help="One or more image paths to process. Supports ~ and environment variables.",
    )
    return [_expand_image_path(value) for value in parser.parse_args().image_paths]


async def main(image_paths: list[Path]) -> None:
    server_params = StdioServerParameters(
        command="uv",
        args=["--directory", str(ROOT), "run", "server.py"],
        env={
            **os.environ,
            "LMSTUDIO_BASE_URL": os.getenv("LMSTUDIO_BASE_URL", "http://127.0.0.1:3004"),
        },
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            for path in image_paths:
                result = await session.call_tool(
                    "vision_chat",
                    {
                        "prompt": "Describe the screenshot, note any UI issues, and summarize the scene.",
                        "image_paths": [str(path)],
                        "detail": "high",
                        "preprocess_mode": "overview",
                        "max_long_side": 1024,
                    },
                )
                print(path)
                if result.structuredContent:
                    print(json.dumps(result.structuredContent, indent=2))
                else:
                    print(json.dumps(result.content, indent=2))


if __name__ == "__main__":
    asyncio.run(main(_parse_image_paths()))
