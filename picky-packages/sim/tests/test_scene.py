"""Run with python -m unittest -v, without a display or robot hardware."""

import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np

from sim.camera import THIRD_CAMERA, VIEWS, apply_view_shortcut, select_view, selected_view
from sim.task import HOLD_SECONDS, PickyTask
from sim.viewer import SceneViewer


class TestScene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = PickyTask()

    def setUp(self):
        self.task.reset()
        self.model = self.task.model
        self.data = self.task.data

    def test_layout_and_cameras(self):
        m, d = self.model, self.data
        self.assertEqual(m.nu, 6)
        self.assertEqual(len(self.task.toys), 12)
        self.assertGreater(m.geom("bin_right").size[2], m.geom("basket_right").size[2])
        self.assertEqual(m.cam_bodyid[m.camera("Third-Cam").id], m.body("tripod").id)
        self.assertEqual(m.cam_bodyid[m.camera("wrist_cam").id], m.body("camera_mount").id)
        top = d.cam("Third-Cam")
        back = top.xmat.reshape(3, 3)[:, 2]
        self.assertAlmostEqual(np.degrees(np.arccos(back[2])), 20, places=5)
        self.assertGreater(back[0], 0)
        self.assertLess(back[1], 0)
        self.assertAlmostEqual(top.xpos[2], 0.65)
        np.testing.assert_allclose(top.xmat, d.geom("camera_body").xmat, atol=1e-8)
        fixed, wrist = top.xpos.copy(), d.cam("wrist_cam").xpos.copy()
        d.qpos[0] += 0.2
        mj.mj_forward(m, d)
        np.testing.assert_allclose(top.xpos, fixed)
        self.assertGreater(np.linalg.norm(d.cam("wrist_cam").xpos - wrist), 0.01)

    def test_view_shortcuts_cycle_fixed_cameras_and_restore_free_view(self):
        cam = mj.MjvCamera()
        select_view(cam, self.model, THIRD_CAMERA)
        for name in (*VIEWS[2:], *VIEWS[:2]):
            apply_view_shortcut(cam, self.model, ord("V"))
            self.assertEqual(selected_view(cam, self.model), name)

        apply_view_shortcut(cam, self.model, ord("F"))
        self.assertEqual(cam.type, mj.mjtCamera.mjCAMERA_FREE)
        self.assertEqual(selected_view(cam, self.model), "free")
        apply_view_shortcut(cam, self.model, ord("V"))
        self.assertEqual(selected_view(cam, self.model), VIEWS[0])

    def test_scene_viewer_dispatches_camera_keys_and_exposes_one_reset_request(self):
        window = Mock(cam=mj.MjvCamera())
        window.lock.side_effect = nullcontext
        scene_viewer = SceneViewer(self.task)
        self.task.target = "bunny-plush"
        with (
            patch("mujoco.viewer.launch_passive", return_value=nullcontext(window)) as launch,
            patch("sim.viewer.draw_target_marker") as marker,
            scene_viewer.open(),
        ):
            scene_viewer.show_status(window, "Ready")
            self.assertEqual(selected_view(window.cam, self.model), THIRD_CAMERA)
            marker.assert_called_with(window, self.data, "bunny-plush")
            on_key = launch.call_args.kwargs["key_callback"]
            on_key(ord("V"))
            self.assertTrue(scene_viewer.has_camera_input)
            scene_viewer.show_status(window, "Running")
            self.assertEqual(selected_view(window.cam, self.model), "wrist_cam")
            self.assertFalse(scene_viewer.has_camera_input)
            marker.assert_called_with(window, self.data, None)
            on_key(ord("F"))
            on_key(ord("R"))
            scene_viewer.show_status(window, "Running")
            self.assertEqual(selected_view(window.cam, self.model), "free")
            self.assertTrue(scene_viewer.reset_requested)
            self.assertTrue(scene_viewer.take_reset_request())
            self.assertFalse(scene_viewer.take_reset_request())
            self.assertEqual(self.task.target, "bunny-plush")

    def test_reachable_above_pile_and_bin(self):
        # Static joint configurations in radians. These do not encode a grasp.
        m, d = self.model, self.data
        for target, joints in (
            ((-0.020, 0.217, 0.160), (-0.2004, -1.3273, 0.7879, 1.0851, -1.57, 0.4)),
            ((0.057, 0.287, 0.190), (0.1634, -0.7505, 0.5367, 0.5999, -1.57, 0.4)),
        ):
            d.qpos[:6] = joints
            mj.mj_forward(m, d)
            self.assertTrue(np.all(d.qpos[:6] >= m.jnt_range[:6, 0]))
            self.assertTrue(np.all(d.qpos[:6] <= m.jnt_range[:6, 1]))
            tips = [d.geom(jaw + "_jaw_sph_tip1").xpos for jaw in ("fixed", "moving")]
            np.testing.assert_allclose(np.mean(tips, axis=0), target, atol=0.001)
            self.assertNotIn(self.task.robot, m.body_rootid[m.geom_bodyid[d.contact.geom]])

    def test_stable_pile(self):
        t = self.task
        initial = self.data.qpos.copy()
        for _ in range(round(10 / self.model.opt.timestep)):
            self.assertIsNone(t.step())
        self.assertTrue(np.isfinite(self.data.qpos).all())
        self.assertFalse(self.data.warning.number.any())
        for body, name in t.toys.items():
            pos = self.data.xipos[body]
            for floor in ("basket_floor", "basket_rear_floor"):
                geom = self.model.geom(floor)
                if np.all(abs(pos[:2] - geom.pos[:2]) < geom.size[:2]):
                    break
            else:
                self.fail(f"{name} outside basket at {pos}")
            self.assertGreater(pos[2], 0)
        t.reset()
        np.testing.assert_allclose(self.data.qpos, initial)

    def test_release_each_toy_in_bin(self):
        # Isolate the detector from the policy: move one free body above the bin
        # and let it fall. This tests all 12 shapes, not the robot's grasp.
        m, d, task = self.model, self.data, self.task
        for name in task.toys.values():
            with self.subTest(name=name):
                task.reset()
                floor = m.geom("bin_floor")
                pose = d.joint(name + "_free").qpos
                pose[:3] = (*floor.pos[:2], 0.190)
                pose[3:] = (1, 0, 0, 0)
                mj.mj_forward(m, d)
                for _ in range(round(HOLD_SECONDS / m.opt.timestep)):
                    self.assertIsNone(task.step())
                for _ in range(round(2 / m.opt.timestep)):
                    if task.step():
                        break
                self.assertEqual(task.delivered, name)
                task.reset()
                self.assertIsNone(task.delivered)


if __name__ == "__main__":
    unittest.main()
