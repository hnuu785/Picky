"""Headless checks for random, reproducible and stable recording starts."""

import unittest

import mujoco as mj
import numpy as np

from sim.pile import randomize_pile
from sim.task import PickyTask


class TestPile(unittest.TestCase):
    def test_randomized_starts(self):
        task = PickyTask()
        model, data = task.model, task.data
        sizes = model.geom_size.copy()
        starts = []
        for seed in (0, 1, 0):
            task.reset()
            randomize_pile(task, np.random.default_rng(seed))
            self.assertIs(task.data, data)
            self.assertEqual(data.time, 0)
            np.testing.assert_array_equal(data.qvel, 0)
            np.testing.assert_allclose(data.qpos[:6], task.ready_pose)
            np.testing.assert_allclose(data.ctrl, task.ready_pose)
            np.testing.assert_array_equal(model.geom_size, sizes)
            starts.append(data.qpos[6:].copy())
            initial = data.xipos[task.toy_ids].copy()
            for elapsed in (0, 3):
                if elapsed:
                    mj.mj_step(model, data, nstep=round(elapsed / model.opt.timestep))
                    mj.mj_forward(model, data)
                self.assertFalse(data.warning.number.any())
                self.assertNotIn(task.robot, model.body_rootid[model.geom_bodyid[data.contact.geom]])
                positions = data.xipos[task.toy_ids]
                self.assertLess(np.linalg.norm(positions - initial, axis=1).max(), 0.002)
                for x, y, z in positions:
                    self.assertTrue(-0.105 < x < 0.105 and 0.125 < y < 0.335 and z > 0.005)
                    self.assertTrue(x < 0.004 or y < 0.234)

        np.testing.assert_array_equal(starts[0], starts[2])
        self.assertFalse(np.allclose(starts[0], starts[1]))
