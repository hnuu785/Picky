"""Check the wrist inset without opening a window or requiring OpenGL."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np

from sim.wrist_view import WristInset, inset_rect


class TestWristView(unittest.TestCase):
    def test_layout(self):
        for w, h in ((1600, 1200), (2016, 1308), (1920, 1080), (640, 840)):
            with self.subTest(size=(w, h)):
                rect = inset_rect(mj.MjrRect(20, 10, w, h))
                self.assertEqual(rect.width * 3, rect.height * 4)
                self.assertGreater(rect.left, 20 + w / 2)
                self.assertGreater(rect.bottom, 10 + h / 2)
                right = 20 + w - rect.left - rect.width
                top = 10 + h - rect.bottom - rect.height
                self.assertEqual(right, top)
                self.assertGreater(top, 0)
                if w / h >= 4 / 3:
                    self.assertGreater(rect.left, 20 + w / 2 + 0.24 * h)
        self.assertIsNone(inset_rect(None))
        self.assertIsNone(inset_rect(mj.MjrRect(0, 0, 0, 0)))

    @patch("sim.camera.mj.Renderer")
    def test_pause_resize_hide_and_reset(self, make):
        renderer = make.return_value
        renderer.render.return_value = np.full((480, 640, 3), 127, dtype=np.uint8)
        window = Mock(viewport=mj.MjrRect(0, 0, 1600, 1200))
        data = SimpleNamespace(time=1.0)
        with WristInset(Mock()) as inset:
            inset.update(window, data, True)
            inset.pending.result(timeout=3)
            inset.update(window, data, True)
            renderer.update_scene.assert_called_once_with(data, camera="wrist_cam")
            rect, pixels = window.set_images.call_args.args[0]
            self.assertEqual(pixels.shape, (rect.height, rect.width, 3))
            self.assertIsNone(inset.pending)

            window.viewport = mj.MjrRect(0, 0, 1280, 720)
            inset.update(window, data, True)
            inset.pending.result(timeout=3)
            data.time = 0
            inset.update(window, data, True)
            window.set_images.assert_called_once()  # Discard the pre-reset image.
            inset.pending.result(timeout=3)
            inset.update(window, data, True)
            self.assertEqual(window.set_images.call_count, 2)
            inset.update(window, data, False)
            window.clear_images.assert_called_once()
        renderer.close.assert_called_once()
