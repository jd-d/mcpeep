from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "process_custom_images.py"
_SPEC = importlib.util.spec_from_file_location("lmstudio_process_custom_images", SCRIPT_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"Unable to load script module from {SCRIPT_PATH}")

process_custom_images = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(process_custom_images)


class ProcessCustomImagesPathTests(unittest.TestCase):
    def test_expand_image_path_expands_home_and_environment_variables(self) -> None:
        with patch.dict(
            os.environ,
            {
                "USERPROFILE": r"C:\Users\alice",
                "IMAGE_ROOT": r"D:\captures",
            },
            clear=False,
        ):
            self.assertEqual(
                process_custom_images._expand_image_path(r"~\inputs\shot.png"),
                Path(r"C:\Users\alice\inputs\shot.png"),
            )
            self.assertEqual(
                process_custom_images._expand_image_path(r"%IMAGE_ROOT%\shot.png"),
                Path(r"D:\captures\shot.png"),
            )
