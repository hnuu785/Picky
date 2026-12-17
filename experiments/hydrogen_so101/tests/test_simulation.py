"""Offline physics and pipeline checks. No live API, OpenGL context, or real robot."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import agent
from camera import Observation, unproject
from evaluation import delivered_dolls
from main import run
from robot import MotionError, pick_and_deliver
from simulation import COLORS, load_scene


def observation() -> Observation:
    # Camera z=0.65 m, surface z=0.034 m, looking straight down.
    return Observation(Image.new("RGB", (640, 480)), np.full((480, 640), .616))


class PhysicsTests(unittest.TestCase):
    def test_three_real_physics_deliveries(self):
        for color in COLORS:
            with self.subTest(color=color):
                m, d = load_scene()
                xy = d.body(color).xpos[:2].copy()
                self.assertEqual(pick_and_deliver(m, d, xy, color), [color])
                self.assertEqual(delivered_dolls(m, d), [color])

    def test_wrong_object_stops_before_transfer(self):
        m, d = load_scene()
        visited = set()
        with self.assertRaisesRegex(MotionError, "Lift"):
            pick_and_deliver(m, d, np.array([.2, 0]), "blue", visited.add)
        self.assertNotIn("Transfer", visited)
        self.assertEqual(delivered_dolls(m, d), [])

    def test_no_motion_outside_workspace(self):
        m, d = load_scene()
        with self.assertRaises(MotionError):
            pick_and_deliver(m, d, np.array([.35, .5]), "blue")
        self.assertEqual(d.time, 0)

    def test_projection_and_bad_depth(self):
        m, d = load_scene()
        image = observation()
        point = (539., 487.)
        self.assertEqual(image.pixel(point), (311, 258))
        np.testing.assert_allclose(unproject(m, d, image, point), [.19096, -.06967, .034], atol=1e-5)
        image.depth_m[258, 311] = .646
        with self.assertRaises(ValueError):
            unproject(m, d, image, point)


class TrialTests(unittest.TestCase):
    def trial(self, decision, request="파란 인형 뽑아줘", expect=None):
        args = argparse.Namespace(mode="hydrogen", preview=False, instruction=request,
                                  viewer=False, expect=expect, no_video=True)
        with tempfile.TemporaryDirectory() as tmp, patch("main.observe", return_value=observation()), \
                patch("agent.decide", return_value=decision) as decide, redirect_stdout(io.StringIO()):
            output = Path(tmp)
            code = run(args, output)
            result = json.loads((output / "result.json").read_text())
            decide.assert_called_once()
            self.assertEqual(decide.call_args.args[0], request)
            return code, result

    def test_point_drives_physics_without_recentering(self):
        pick = agent.Decision("pick", "blue", (539., 487.), "Blue torso")
        code, result = self.trial(pick)
        self.assertEqual(code, 0)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["lifted"], ["blue"])
        self.assertEqual(result["delivered"], ["blue"])
        np.testing.assert_allclose(result["pick_xy_m"], [.19096, -.06967], atol=1e-5)

    def test_uncertain_intent_does_not_get_scored_as_success(self):
        pick = agent.Decision("pick", "blue", (539., 487.), "Closest")
        code, result = self.trial(pick, "배출구에 제일 가까운 인형을 뽑아줘")
        self.assertNotEqual(code, 0)
        self.assertEqual(result["status"], "delivered_unverified")

    def test_missing_and_wrong_color_never_move(self):
        for decision, status in [
            (agent.Decision("stop", None, None, "Missing"), "stopped"),
            (agent.Decision("pick", "red", (400., 500.), "Red"), "wrong_selection"),
        ]:
            with self.subTest(status=status):
                code, result = self.trial(decision)
                self.assertNotEqual(code, 0)
                self.assertEqual(result["status"], status)
                self.assertEqual(result["simulation_seconds"], 0)
