"""Headless relocation checks on the actual scanned meshes."""

import json
import unittest

import mujoco
import numpy as np

from relocation_check import check_relocation
from simulation import load_clutter


class RelocationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _ = load_clutter(1, 3)

    def setUp(self):
        self.data = mujoco.MjData(self.model)
        self.obstacle = "goods_01_orca"
        self.target = "goods_04_bus"
        self.place(self.obstacle, .20, .055)
        self.place(self.target, .20, -.025)
        self.place("goods_02_dragon", .233, -.07)
        mujoco.mj_step(self.model, self.data, nstep=800)

    def place(self, name, x, y, z=.015):
        self.data.joint(name + "_joint").qpos[:] = [x, y, z, 1, 0, 0, 0]

    def score(self, start=(.2, 0), destination=(.2, .055)):
        mujoco.mj_forward(self.model, self.data)
        return check_relocation(self.model, self.data, self.obstacle, np.array(start),
                                self.target, np.array(destination))

    def test_settled_in_source(self):
        result = self.score()
        self.assertTrue(result["success"], result)
        self.assertTrue(json.loads(json.dumps(result))["success"])

    def test_distance_and_target_checks(self):
        self.assertFalse(self.score(start=(.2, .05))["checks"]["moved"])
        self.assertFalse(self.score(destination=(.2, -.05))["checks"]["near_destination"])
        self.place(self.target, .22, .03)
        self.assertFalse(self.score()["checks"]["separated"])
        self.place(self.target, .36, .03)
        self.assertFalse(self.score()["checks"]["target_inside"])

    def test_moving_or_floating_obstacle(self):
        velocity = self.data.joint(self.obstacle + "_joint").qvel
        velocity[0] = .08
        self.assertFalse(self.score()["checks"]["settled"])
        velocity[:] = 0
        self.place(self.obstacle, .20, .055, .03)
        self.assertFalse(self.score()["checks"]["settled"])

    def test_overhanging_and_unintended_delivery(self):
        self.place(self.obstacle, .27, .055)
        self.assertFalse(self.score()["checks"]["obstacle_inside"])
        self.place("goods_02_dragon", .20, -.18)
        self.assertFalse(self.score()["checks"]["exit_clear"])
