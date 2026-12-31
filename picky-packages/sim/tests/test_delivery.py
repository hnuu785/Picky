"""Target-only episode outcomes in the real contact solver, without a viewer."""

import unittest

import mujoco as mj
import numpy as np

from sim.task import HOLD_SECONDS, PickyTask


class TestDelivery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = PickyTask()

    def setUp(self):
        self.task.reset()
        self.task.target = "bunny-plush"
        self.model, self.data = self.task.model, self.task.data

    def drop(self, name, height=0.190):
        floor = self.model.geom(self.task.bin_floor)
        joint = self.data.joint(name + "_free")
        joint.qpos[:] = (*floor.pos[:2], height, 1, 0, 0, 0)
        joint.qvel[:] = 0
        mj.mj_forward(self.model, self.data)

    def until_result(self):
        for _ in range(round(2 / self.model.opt.timestep)):
            name = self.task.step()
            if name or self.task.failure:
                return name
        self.fail("No terminal result")

    def test_target_alone_must_settle(self):
        self.drop(self.task.target)
        for _ in range(round(HOLD_SECONDS / self.model.opt.timestep)):
            self.assertIsNone(self.task.step())
        self.assertEqual(self.until_result(), self.task.target)
        self.assertIsNone(self.task.failure)

    def test_wrong_delivery_is_terminal_until_reset(self):
        self.drop("penguin-plush")
        self.assertIsNone(self.until_result())
        self.assertIn("penguin-plush", self.task.failure)
        self.drop(self.task.target)
        self.assertIsNone(self.task.step())
        self.assertIsNone(self.task.delivered)
        self.task.reset()
        self.assertIsNone(self.task.failure)
        self.assertIsNone(self.task.target)

    def test_late_second_drop_blocks_success_even_when_stacked(self):
        self.drop(self.task.target)
        # The second toy is still airborne when the first would otherwise qualify.
        for _ in range(round(1 / self.model.opt.timestep)):
            self.assertIsNone(self.task.step())
            if self.task.since and self.data.time - min(self.task.since.values()) >= HOLD_SECONDS - 0.01:
                break
        else:
            self.fail("Target did not settle")
        self.drop("penguin-plush")
        self.assertIsNone(self.until_result())
        self.assertIn("Multiple", self.task.failure)
        self.assertIsNone(self.task.delivered)
        penguin = self.model.body("penguin-plush").id
        pairs = self.data.contact.geom
        touching_floor = pairs[(pairs == self.task.bin_floor).any(axis=1)]
        self.assertNotIn(penguin, self.model.geom_bodyid[touching_floor])

    def test_toy_passing_above_bin_does_not_fail_episode(self):
        self.drop("penguin-plush", height=0.24)
        for _ in range(25):
            self.assertIsNone(self.task.step())
        self.assertIsNone(self.task.failure)
        self.assertFalse(self.task.since)

    def test_wrong_toy_still_in_gripper_is_not_a_delivery(self):
        self.data.qpos[:6] = self.data.ctrl[:] = (0.21, -0.60, 0.70, 0.42, -1.57, 0.18)
        self.drop("penguin-plush", height=0.10)
        body = self.model.body("penguin-plush").id
        roots = self.model.body_rootid[self.model.geom_bodyid[self.data.contact.geom]]
        self.assertIn(body, roots[np.any(roots == self.task.robot, axis=1)])
        self.assertLess(self.data.xipos[body, 2], self.task.bin_top)
        self.assertIsNone(self.task.step())
        self.assertIsNone(self.task.failure)


if __name__ == "__main__":
    unittest.main()
