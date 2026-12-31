"""Picture-in-picture view of the simulated SO-101 wrist camera."""

from concurrent.futures import ThreadPoolExecutor

import mujoco as mj
import numpy as np
from PIL import Image

from .camera import WRIST_CAMERA, observation_renderer


def inset_rect(viewport):
    """Fit a 4:3 image into the top right, leaving room for the collection bin."""
    if viewport is None or min(viewport.width, viewport.height) < 64:
        return None
    w, h = viewport.width, viewport.height
    gap = min(w, h) // 50
    # The bin's right edge is about 0.24 viewport heights from the center.
    available = max(w // 5, w // 2 - h // 4 - 2 * gap)
    unit = int(min(w * 0.29, h * 0.44, available) // 4)
    width, height = 4 * unit, 3 * unit
    return mj.MjrRect(viewport.left + w - gap - width, viewport.bottom + h - gap - height, width, height)


class WristInset:
    def __init__(self, model):
        self.model = model
        self.renderer = None
        self.pending = None
        self.last_frame = None

    def __enter__(self):
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wrist")
        return self

    def __exit__(self, *_):
        # Create, use and free the OpenGL context on the same thread.
        with self.worker:
            if self.renderer is not None:
                self.worker.submit(self.renderer.close).result()

    def update(self, window, data, visible):
        rect = inset_rect(window.viewport) if visible else None
        if rect is None:
            if self.last_frame is not None:
                window.clear_images()
                self.last_frame = None
            return

        frame = (data.time, rect.left, rect.bottom, rect.width, rect.height)
        if self.pending is not None:
            if not self.pending.done():
                return
            pixels = self.pending.result()
            self.pending = None
            # Drop stale images after a reset, resize or visibility change.
            if self.last_frame and self.last_frame[1:] == frame[1:] and self.last_frame[0] <= data.time:
                window.set_images((rect, pixels))

        if frame == self.last_frame:
            return
        if self.renderer is None:
            self.renderer = self.worker.submit(observation_renderer, self.model).result()
        # Snapshot the scene on the physics thread. Only the worker renders it,
        # with at most one frame in flight so slow draws never queue up.
        self.renderer.update_scene(data, camera=WRIST_CAMERA)
        self.pending = self.worker.submit(self._render, rect)
        self.last_frame = frame

    def _render(self, rect):
        image = Image.fromarray(self.renderer.render())
        image = image.resize((rect.width, rect.height), Image.Resampling.BILINEAR)
        pixels = np.array(image)
        border = max(1, rect.width // 180)
        pixels[:border] = pixels[-border:] = (30, 42, 54)
        pixels[:, :border] = pixels[:, -border:] = (30, 42, 54)
        return pixels
