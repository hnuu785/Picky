"""Pile generation, physical pick regression and re-observation without API or OpenGL."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from agent import ObjectDecision
from clutter import run_clutter
from evaluation import delivered_objects, object_names
from grasp import Grasp, pick_from_pile
from robot import MotionError
from simulation import load_clutter


class PilePhysicsTests(unittest.TestCase):
    def test_drop_is_reproducible_and_uses_seed(self):
        _, first = load_clutter(42)
        _, same = load_clutter(42)
        _, other = load_clutter(43)
        np.testing.assert_allclose(first.qpos, same.qpos)
        self.assertFalse(np.allclose(first.qpos, other.qpos))

    def test_pile_sizes_and_no_escaped_toys(self):
        for count in (3, 5, 10, 20):
            with self.subTest(count=count):
                model, data = load_clutter(100, count)
                names = object_names(model)
                self.assertEqual(len(names), count)
                self.assertTrue(any(n.endswith("_bus") for n in names))
                self.assertEqual(delivered_objects(model, data), [])
                for name in names:
                    x, y, z = data.body(name).xipos
                    self.assertTrue(.125 < x < .275 and -.116 < y < .106 and z > .004)

    def test_replay_recorded_grasp(self):
        # Recorded Phase 3 action, fixed MuJoCo 4.0.1 scene. No pose edits after settling.
        model, data = load_clutter(3917907044)
        grasp = Grasp((.21012813727063617, -.0018168711435143513, .01835727214813232),
                      float(np.deg2rad(20)), .01235727214813232, .2)
        held = pick_from_pile(model, data, grasp, "goods_07_bus", lambda _: None)
        self.assertEqual(held, ["goods_07_bus"])
        self.assertEqual(delivered_objects(model, data), held)


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.demo = MagicMock(viewer=None)
        self.output = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.log = {}
        self.observe = self.enterContext(patch("clutter.observe"))
        self.choose = self.enterContext(patch("clutter.agent.choose_object"))
        self.enterContext(patch("clutter.plan_grasp", return_value=Grasp((.2, 0, .02), 0, .014, .2)))
        self.pick = self.enterContext(patch("clutter.pick_from_pile"))
        self.delivered = self.enterContext(patch("clutter.delivered_objects"))
        self.choose.return_value = ObjectDecision("pick", "bus", (450., 510.), "Visible bus")
        self.observe.return_value.object_at.return_value = "goods_07_bus"

    def run_request(self):
        return run_clutter(self.demo, self.output, self.log, "버스 하나 뽑아줘", "bus", 2, False)

    def test_empty_jaws_trigger_new_observation_without_leaking_identity(self):
        self.pick.side_effect = [[], ["goods_07_bus"]]
        self.delivered.side_effect = [[], ["goods_07_bus"]]
        self.assertEqual(self.run_request(), "success")
        self.assertEqual(self.observe.call_count, 2)
        self.assertEqual(self.choose.call_count, 2)
        self.assertNotIn("goods_", self.choose.call_args.args[-1])
        self.assertEqual(self.log["attempts"][0]["status"], "missed_grasp")

    def test_wrong_delivery_is_terminal(self):
        self.pick.return_value = ["goods_07_bus"]
        self.delivered.return_value = ["goods_07_bus", "goods_15_bus"]
        self.assertEqual(self.run_request(), "wrong_delivery")
        self.pick.assert_called_once()

    def test_collision_is_terminal(self):
        self.pick.side_effect = MotionError("Basket contact")
        with self.assertRaises(MotionError):
            self.run_request()
        self.pick.assert_called_once()

    def test_unmatched_point_never_drives_arm(self):
        self.observe.return_value.object_at.return_value = "goods_02_dragon"
        self.assertEqual(self.run_request(), "wrong_selection")
        self.assertEqual(self.choose.call_count, 2)
        self.pick.assert_not_called()
