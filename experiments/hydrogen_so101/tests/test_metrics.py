"""Test post-hoc scoring with synthetic masks and no OpenGL context."""

import json
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
from PIL import Image

from camera import Observation
from metrics import score_target
from simulation import load_clutter


class MetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.data = load_clutter(1, 3)
        cls.bus = "goods_04_bus"
        cls.blocker = cls.model.body("goods_01_orca").geomadr[0]

    def setUp(self):
        segment = np.empty((200, 200, 2), np.int32)
        segment[:] = (self.model.geom("source_floor").id, mujoco.mjtObj.mjOBJ_GEOM)
        segment[80:120, 94:106, 0] = self.model.body(self.bus).geomadr[0]
        self.full = self.image(segment)
        self.actual = segment.copy()
        self.render = self.enterContext(patch("metrics.observe", return_value=self.full))

    def image(self, segmentation):
        return Observation(Image.new("RGB", (200, 200)), np.full((200, 200), .6),
                           "pile", segmentation)

    def score(self):
        return score_target(self.model, self.data, self.image(self.actual), self.bus)

    def test_reference_is_independent_and_target_is_unchanged(self):
        before = self.data.qpos.copy()
        scores = self.score()
        _, separate, camera = self.render.call_args.args
        self.assertEqual(camera, "pile")
        self.assertIsNot(separate, self.data)
        np.testing.assert_array_equal(self.data.qpos, before)
        np.testing.assert_array_equal(separate.body(self.bus).xpos, self.data.body(self.bus).xpos)
        self.assertGreater(separate.body("goods_01_orca").xpos[0], 1.)
        self.assertEqual(scores["visibility"], 1.)
        self.assertEqual(scores["accessibility"], 1.)
        self.assertEqual(set(scores["policies"].values()), {"pick"})
        self.assertTrue(json.loads(json.dumps(scores))["scorable"])

    def test_visible_but_surrounded(self):
        self.actual[self.actual[:, :, 0] == self.model.geom("source_floor").id, 0] = self.blocker
        scores = self.score()
        self.assertEqual(scores["visibility"], 1.)
        self.assertEqual(scores["accessibility"], 0.)
        self.assertEqual(scores["combined"], .4)
        self.assertEqual(scores["policies"], {"direct": "pick", "visibility": "pick",
                                              "accessibility": "move_obstacle", "combined": "move_obstacle"})

    def test_center_covered(self):
        self.actual[94:106, 94:106, 0] = self.blocker
        scores = self.score()
        self.assertEqual(scores["visibility"], .7)
        self.assertEqual(scores["accessibility"], 0.)
        self.assertAlmostEqual(scores["combined"], .28)

    def test_threshold_includes_equality(self):
        self.actual[80:88, 94:106, 0] = self.blocker
        self.actual[112:120, 94:106, 0] = self.blocker
        scores = self.score()
        self.assertEqual(scores["visibility"], .6)
        self.assertEqual(scores["policies"]["visibility"], "pick")
        self.assertAlmostEqual(scores["combined"], .84)

    def test_fully_hidden_or_missing_reference_is_excluded(self):
        self.actual[:, :, 0] = self.blocker
        for empty_reference in (False, True):
            with self.subTest(empty_reference=empty_reference):
                if empty_reference:
                    self.render.return_value = self.image(self.actual)
                scores = self.score()
                self.assertFalse(scores["scorable"])
                self.assertEqual(scores["combined"], 0.)
