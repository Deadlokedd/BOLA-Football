from __future__ import annotations

import shlex
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "scripts" / "run_all_preflight.sh"


def _run_shell(command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-lc", command],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


class RunAllPreflightTest(unittest.TestCase):
    def test_resolve_vision_python_uses_vision_venv_by_default(self) -> None:
        result = _run_shell(
            f"source {shlex.quote(str(HELPER))}; "
            f"resolve_vision_python_executable {shlex.quote(str(ROOT))}"
        )

        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertEqual(
            result.stdout.strip(),
            str(ROOT / "vision" / "venv" / "bin" / "python"),
        )

    def test_preflight_vision_detects_missing_modules_in_web_runtime(self) -> None:
        web_python = ROOT / ".venv" / "bin" / "python"
        result = _run_shell(
            f"source {shlex.quote(str(HELPER))}; "
            f"ensure_python_modules vision {shlex.quote(str(web_python))} torch mmpose mmcv PIL"
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("torch", result.stderr)
        self.assertIn("mmpose", result.stderr)
        self.assertIn("mmcv", result.stderr)

    def test_run_all_preflight_only_reports_selected_runtime(self) -> None:
        result = _run_shell("./run_all.sh --preflight-only")

        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("Preflight OK.", result.stdout)
        self.assertIn(
            f"VISION_PYTHON_EXECUTABLE={ROOT / 'vision' / 'venv' / 'bin' / 'python'}",
            result.stdout,
        )


if __name__ == "__main__":
    unittest.main()
