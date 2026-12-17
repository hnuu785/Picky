"""Check the Phase 4 decision loop without a network request or viewer."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from agent import Action
from camera import Observation
from evaluation import delivered_objects
from grasp import Grasp, pick_from_pile, plan_grasp
from layouts import load_comparison
from rearrange import run_rearrangement
from relocation_check import check_relocation

BUS, ORCA = "goods_04_bus", "goods_01_orca"
MOVE = Action("move_obstacle", "bus", (350, 501), "orca", (410, 494), "Blocked")
PICK = Action("pick", "bus", (402, 500), None, None, "Clear")


class RearrangementPhysicsTests(unittest.TestCase):
    def test_shallow_relocation_lifts_only_the_blocker(self):
        model, data = load_comparison(True)
        # Replay the measured point and depth. Synthetic jaw clearance along
        # the recorded -30 degree axis avoids needing OpenGL in this test.
        point = (405., 485.)
        depth = np.full((480, 640), .590158224105835, dtype=np.float32)
        image = Observation(Image.new("RGB", (640, 480)), depth, "pile")
        u, v = image.pixel(point)
        rows, cols = np.ogrid[:480, :640]
        across = .5 * (cols - u) - np.cos(np.deg2rad(30)) * (rows - v)
        depth[(abs(across) <= 10) & (np.hypot(cols - u, rows - v) > 20)] += .025
        direct = plan_grasp(model, data, image, point, "orca")
        move = plan_grasp(model, data, image, point, "orca", relocating=True)
        self.assertAlmostEqual(move.yaw_rad, np.deg2rad(-30))
        self.assertAlmostEqual(direct.surface_xyz_m[2] - direct.grip_z_m, .009)
        self.assertAlmostEqual(move.surface_xyz_m[2] - move.grip_z_m, .007)
        # A shallower 6 mm bus grasp must never be deepened by the 7 mm cap.
        self.assertEqual(plan_grasp(model, data, image, point, "bus", relocating=True),
                         plan_grasp(model, data, image, point, "bus"))
        start = data.body(ORCA).xipos[:2].copy()
        destination = np.array([.2002962808452778, -.06218220313861656])
        held = pick_from_pile(model, data, move, ORCA, lambda _: None, place_xy=destination)
        self.assertEqual(held, [ORCA])
        result = check_relocation(model, data, ORCA, start, BUS, destination)
        self.assertTrue(result["success"], result)
        self.assertEqual(delivered_objects(model, data), [])

    def test_replay_in_bin_move_and_delivery(self):
        # Grasp plans recorded from the combined policy in the blocked scene.
        # Only actuators move the toys after the initial drop.
        model, data = load_comparison(True)
        start = data.body(ORCA).xipos[:2].copy()
        destination = np.array([.2002962808452778, -.06218220313861656])
        orca = Grasp((.198580769300812, .020262306445546704, .02985310077667236),
                     np.deg2rad(-50), .020853100776672358, .30)
        bus = Grasp((.20549864858054148, .03406934517753142, .018300707340240474),
                    np.deg2rad(120), .012300707340240474, .20)
        held = pick_from_pile(model, data, orca, ORCA, lambda _: None, place_xy=destination)
        self.assertEqual(held, [ORCA])
        result = check_relocation(model, data, ORCA, start, BUS, destination)
        self.assertTrue(result["success"], result)
        self.assertEqual(delivered_objects(model, data), [])
        self.assertEqual(pick_from_pile(model, data, bus, BUS, lambda _: None), [BUS])
        self.assertEqual(delivered_objects(model, data), [BUS])


class RearrangeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.output = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.demo = MagicMock(viewer=None)
        self.demo.model, self.demo.data = load_comparison(True)
        self.log = {}
        first, second = MagicMock(), MagicMock()
        first.object_at.side_effect = lambda model, p: ORCA if p == MOVE.obstacle_yx else BUS
        second.object_at.return_value = BUS
        self.observe = self.enterContext(patch("rearrange.observe", side_effect=[first, second]))
        self.ask = self.enterContext(patch("rearrange.agent.choose_action", side_effect=[MOVE, PICK]))
        self.enterContext(patch("rearrange.score_target", return_value={}))
        self.enterContext(patch("rearrange.unproject", return_value=np.array([.2, .033, .018])))
        self.enterContext(patch("rearrange.plan_grasp", return_value=Grasp((.20, .02, .03), 0, .02, .3)))
        self.space = self.enterContext(patch("rearrange.find_free_space", return_value=np.array([.20, -.06])))
        self.enterContext(patch("rearrange.mark_destination"))
        self.motion = self.enterContext(patch("rearrange.pick_from_pile", side_effect=[[ORCA], [BUS]]))
        self.exit = self.enterContext(patch("rearrange.delivered_objects", side_effect=[[], [BUS]]))
        self.verify = self.enterContext(patch("rearrange.check_relocation", return_value={"success": True}))

    def request(self):
        return run_rearrangement(self.demo, self.output, self.log, "버스 하나 뽑아줘", "bus", False)

    def test_openai_uses_two_fresh_views_without_hydrogen_or_masks_as_policy(self):
        with (patch("rearrange.openai_agent.choose_action", side_effect=[MOVE, PICK]) as ask,
              patch("rearrange.choose_baseline") as baseline):
            status = run_rearrangement(self.demo, self.output, self.log, "버스 하나 뽑아줘",
                                       "bus", False, "openai")
        self.assertEqual(status, "success")
        self.assertEqual(self.log["policy"], "openai")
        self.assertEqual(self.log["model"], "gpt-6.1-terra")
        first, second = ask.call_args_list
        self.assertIsNot(first.args[1], second.args[1])
        self.assertEqual(first.args[2], "")
        self.assertIn("Only pick or stop", second.args[2])
        baseline.assert_not_called()
        self.ask.assert_not_called()

    def test_same_instruction_fresh_observation(self):
        self.assertEqual(self.request(), "success")
        first, second = self.ask.call_args_list
        self.assertEqual(first.args[0], second.args[0])
        self.assertIsNot(first.args[1], second.args[1])
        self.assertNotIn("goods_", second.args[2])
        self.assertNotIn("blocked", first.args[2])
        self.assertEqual(self.log["relocations"], 1)
        self.assertIsNotNone(self.motion.call_args_list[0].kwargs["place_xy"])
        self.assertIsNone(self.motion.call_args_list[1].kwargs["place_xy"])

    def test_direct_pick_skips_clearance(self):
        self.ask.side_effect = [PICK]
        self.motion.side_effect = self.exit.side_effect = [[BUS]]
        self.assertEqual(self.request(), "success")
        self.assertEqual(self.log["relocations"], 0)
        self.space.assert_not_called()
        self.motion.assert_called_once()

    def test_no_motion_or_baseline_if_hydrogen_fails(self):
        self.ask.side_effect = RuntimeError("Hydrogen request failed (HTTP 503).")
        with patch("rearrange.choose_baseline") as baseline:
            with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
                self.request()
        baseline.assert_not_called()
        self.motion.assert_not_called()

    def test_model_unavailable_after_move(self):
        self.ask.side_effect = [MOVE, RuntimeError("HTTP 503")]
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            self.request()
        self.motion.assert_called_once()
        self.assertEqual(self.log["relocations"], 1)
        self.assertEqual(self.log["delivered"], [])

    def test_one_move_limit(self):
        self.ask.side_effect = [MOVE, MOVE]
        self.assertEqual(self.request(), "relocation_limit")
        self.motion.assert_called_once()

    def test_no_clear_landing_zone(self):
        self.space.side_effect = ValueError("No space")
        with self.assertRaisesRegex(ValueError, "No space"):
            self.request()
        self.motion.assert_not_called()

    def test_failed_relocation_prevents_delivery(self):
        self.verify.return_value = {"success": False}
        self.assertEqual(self.request(), "relocation_failed")
        self.motion.assert_called_once()
        self.ask.assert_called_once()

    def test_different_target_prevents_delivery(self):
        self.ask.side_effect = [MOVE, PICK]
        second = MagicMock()
        second.object_at.return_value = "goods_07_bus"
        self.observe.side_effect = [next(self.observe.side_effect), second]
        self.assertEqual(self.request(), "different_target")
        self.motion.assert_called_once()
