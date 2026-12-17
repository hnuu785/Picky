"""Depth-only in-bin placement checks. No rendering or model request is required."""

import unittest

import mujoco
import numpy as np
from PIL import Image

from camera import Observation
from placement import find_free_space


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody>
              <camera name="pile" pos=".2 -.005 .62" fovy="26"/>
              <geom name="source_floor" type="box" pos=".2 -.005 .002" size=".075 .111 .002"/>
            </worldbody></mujoco>
        """)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.image = Observation(Image.new("RGB", (640, 480)), np.full((480, 640), .59), "pile")
        r, c = np.ogrid[:480, :640]
        scale = .616 * 2 * np.tan(np.deg2rad(13)) / 480
        self.x = .2 + (c + .5 - 320) * scale
        self.y = -.005 + (240 - r - .5) * scale

    def clear_disk(self, x, y, radius):
        self.image.depth_m[np.hypot(self.x - x, self.y - y) < radius] = .616

    def find(self):
        return find_free_space(self.model, self.data, self.image,
                               np.array([.2, .018]), np.array([.2, -.005]))

    def test_single_opening_in_a_crowded_bin(self):
        self.clear_disk(.21, -.065, .030)
        np.testing.assert_allclose(self.find(), [.21, -.065], atol=.003)

    def test_insufficient_or_unknown_space(self):
        self.clear_disk(.2, -.070, .024)
        with self.assertRaises(ValueError):
            self.find()
        self.image.depth_m.fill(np.nan)
        with self.assertRaises(ValueError):
            self.find()

    def test_avoid_both_original_positions_and_walls(self):
        self.image.depth_m.fill(.616)
        landing = self.find()
        for protected in ([.2, .018], [.2, -.005]):
            self.assertGreaterEqual(np.linalg.norm(landing - protected), .055)
        self.assertTrue(np.all(abs(landing - [.2, -.005]) <= [.049, .085]))

    def test_cannot_land_outside_the_source_bin(self):
        self.clear_disk(.2, -.135, .045)
        with self.assertRaises(ValueError):
            self.find()
