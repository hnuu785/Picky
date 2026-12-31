"""Exercise the configured ready pose without a viewer or a serial device."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from sim.robot import JOINTS
from sim.task import PickyTask

from picky_robot.settings import load_ready_pose


class TestReadyPose(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "robot-config.json"
        self.enterContext(patch("picky_robot.settings.ROBOT_CONFIG_PATH", self.path))
        self.pose = dict(zip(JOINTS, [-5, -80, 20, 85, -90, 23], strict=True))
        self.write_pose(self.pose)
        self.task = PickyTask(ready_pose_loader=load_ready_pose)

    def write_pose(self, pose):
        config = {"port": None, "leader_id": "test", "ready_pose_deg": pose}
        self.path.write_text(json.dumps(config), encoding="utf-8")

    def assert_pose(self, pose):
        for name, degrees in pose.items():
            angle = np.deg2rad(degrees)
            self.assertAlmostEqual(self.task.data.joint(name).qpos[0], angle)
            self.assertAlmostEqual(self.task.data.actuator(name).ctrl[0], angle)

    def test_start_and_reload_on_reset(self):
        self.assert_pose(self.pose)
        pile = self.task.data.qpos[6:].copy()
        self.task.step()
        changed = dict(reversed({**self.pose, "shoulder_pan": 4.5, "gripper": 27}.items()))
        self.write_pose(changed)
        self.task.reset()
        self.assert_pose(changed)
        np.testing.assert_array_equal(self.task.data.qpos[6:], pile)
        np.testing.assert_array_equal(self.task.data.qvel, 0)

    def test_invalid_pose(self):
        missing = self.pose.copy()
        del missing["elbow_flex"]
        invalid = [missing, {**self.pose, "extra": 0}]
        invalid.extend({**self.pose, "gripper": x} for x in (True, None, "23", float("nan"), -11, 101))
        invalid.append({**self.pose, "shoulder_lift": -101})
        for pose in invalid:
            with self.subTest(pose=pose), self.assertRaises(ValueError):
                self.write_pose(pose)
                load_ready_pose(self.task.model)
