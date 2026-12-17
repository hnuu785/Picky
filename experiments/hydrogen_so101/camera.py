"""Overhead RGB-D observation. Point order is [y, x] in the model and [x, y] in MuJoCo."""

from dataclasses import dataclass

import mujoco
import numpy as np
from PIL import Image, ImageDraw


@dataclass
class Observation:
    rgb: Image.Image
    depth_m: np.ndarray
    camera_name: str = "overhead"
    segmentation: np.ndarray | None = None

    def object_at(self, model: mujoco.MjModel, point_yx: tuple[float, float]) -> str | None:
        """For scoring only. Do not pass object identities to the policy or pose solver."""
        if self.segmentation is None:
            return None
        x, y = self.pixel(point_yx)
        geom_id, kind = self.segmentation[y, x]
        if kind != mujoco.mjtObj.mjOBJ_GEOM or geom_id < 0:
            return None
        name = model.body(model.geom_bodyid[geom_id]).name
        return name if name.startswith("goods_") else None

    def pixel(self, point_yx: tuple[float, float]) -> tuple[int, int]:
        y, x = point_yx
        if not (0 <= y < 1000 and 0 <= x < 1000):
            raise ValueError("Point outside the camera image.")
        return int(x * self.rgb.width / 1000), int(y * self.rgb.height / 1000)

    def marked(self, point_yx: tuple[float, float]) -> Image.Image:
        image = self.rgb.copy()
        draw = ImageDraw.Draw(image)
        u, v = self.pixel(point_yx)
        draw.ellipse((u - 12, v - 12, u + 12, v + 12), outline="#121525", width=4)
        draw.ellipse((u - 11, v - 11, u + 11, v + 11), outline="#53ffed", width=2)
        draw.ellipse((u - 3, v - 3, u + 3, v + 3), fill="#ff3068", outline="white")
        return image


def observe(model: mujoco.MjModel, data: mujoco.MjData, name: str = "overhead") -> Observation:
    with mujoco.Renderer(model, height=480, width=640) as camera:
        camera.update_scene(data, camera=name)
        rgb = Image.fromarray(camera.render().copy())
        camera.enable_depth_rendering()
        camera.update_scene(data, camera=name)
        depth = camera.render().copy()
        segmentation = None
        if name == "pile":
            camera.disable_depth_rendering()
            camera.enable_segmentation_rendering()
            camera.update_scene(data, camera=name)
            segmentation = camera.render().copy()
    return Observation(rgb, depth, name, segmentation)


def unproject(model: mujoco.MjModel, data: mujoco.MjData, observation: Observation,
              point_yx: tuple[float, float]) -> np.ndarray:
    """Use the depth at Hydrogen's point. No color search or simulator object labels."""
    u, v = observation.pixel(point_yx)
    depth = observation.depth_m[v, u]
    width, height = observation.rgb.size
    camera = model.camera(observation.camera_name)
    focal = height / (2 * np.tan(np.deg2rad(camera.fovy[0]) / 2))
    # The camera looks down its local -Z axis. Pixel rows grow downward.
    ray = np.array([(u + .5 - width / 2) / focal, (height / 2 - v - .5) / focal, -1.])
    world = data.cam_xpos[camera.id] + depth * (data.cam_xmat[camera.id].reshape(3, 3) @ ray)
    if observation.camera_name == "pile":
        if not np.isfinite(world).all() or not .009 <= world[2] <= .12:
            raise ValueError("Selected point outside the toy height range.")
    elif not np.isfinite(world).all() or not .027 <= world[2] <= .04:
        raise ValueError("Selected point is not at the expected doll surface height.")
    return world
