"""Phase 4 CLI dispatch without a viewer, API calls or credentials."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

from main import parse_args, run


REQUEST = "버스 하나 뽑아줘"
OPENAI = ["--scene", "rearrange", "--policy", "openai"]


class CliTests(unittest.TestCase):
    def test_openai_dispatch_and_log(self):
        args = parse_args([*OPENAI, "--layout", "blocked", "--viewer", REQUEST])
        self.assertEqual(args.mode, "openai")
        with (
            patch("main.load_comparison", return_value=(None, None)) as load,
            patch("main.Playback"),
            patch("main.run_rearrangement", return_value="success") as arrange,
            patch("main.save_results"),
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(run(args, Path(".")), 0)
        load.assert_called_once_with(blocked=True)
        _, _, log, *params = arrange.call_args.args
        self.assertEqual(log["mode"], "openai")
        self.assertEqual(params, [REQUEST, "bus", True, "openai"])

    def test_openai_preview_requires_no_instruction(self):
        self.assertTrue(parse_args([*OPENAI, "--preview"]).preview)

    def test_invalid_openai_options(self):
        for argv in (
            OPENAI, [*OPENAI, "  "], [*OPENAI, "--expect", "bus"],
            [*OPENAI, "--mode", "hydrogen", REQUEST],
            [*OPENAI, "--mode", "motion", REQUEST],
            [*OPENAI, "--target", "blue", REQUEST],
            ["--scene", "clutter", "--policy", "openai", REQUEST],
            ["--policy", "openai", REQUEST],
        ):
            with self.subTest(argv=argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                parse_args(argv)
            self.assertEqual(error.exception.code, 2)

    def test_existing_modes_and_baselines(self):
        self.assertEqual(parse_args([]).mode, "motion")
        for scene in ("clutter", "rearrange"):
            self.assertEqual(parse_args(["--scene", scene, REQUEST]).mode, "hydrogen")
        args = parse_args(["--scene", "rearrange", "--policy", "combined", "--expect", "bus"])
        self.assertEqual(args.mode, "baseline")
