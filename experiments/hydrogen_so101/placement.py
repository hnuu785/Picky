"""Choose an in-bin landing site from one overhead depth image."""

import cv2
import mujoco
import numpy as np

from camera import Observation

LANDING_RADIUS_M = .026
MIN_SEPARATION_M = .055


def find_free_space(model: mujoco.MjModel, data: mujoco.MjData, image: Observation,
                    obstacle_xy: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    """Return world XY in metres. A partly hidden floor is treated as occupied."""
    camera = model.camera(image.camera_name)
    origin = data.cam_xpos[camera.id]
    rotation = data.cam_xmat[camera.id].reshape(3, 3)
    if not np.allclose(rotation[:, 2], [0, 0, 1]):
        raise ValueError("Placement requires a downward-facing camera.")

    floor = model.geom("source_floor")
    center = data.geom_xpos[floor.id]
    floor_depth = origin[2] - (center[2] + floor.size[2])
    depth = image.depth_m
    height, width = depth.shape
    scale = 2 * floor_depth * np.tan(np.deg2rad(camera.fovy[0]) / 2) / height
    row, col = np.ogrid[:height, :width]
    dx = (col + .5 - width / 2) * scale
    dy = (height / 2 - row - .5) * scale
    x = origin[0] + rotation[0, 0] * dx + rotation[0, 1] * dy
    y = origin[1] + rotation[1, 0] * dx + rotation[1, 1] * dy
    wall = np.minimum(floor.size[0] - abs(x - center[0]), floor.size[1] - abs(y - center[1]))
    free = (wall > 0) & (np.abs(depth - floor_depth) < .001)

    # A tall object's visible top and its vertical footprint can differ by a few
    # millimetres near the image edges. Reserve both when checking the landing disk.
    v, u = np.nonzero((depth > 0) & (depth < floor_depth - .001))
    ratio = depth[v, u] / floor_depth
    floor_u = ((u + .5 - width / 2) * ratio + width / 2).astype(int)
    floor_v = ((v + .5 - height / 2) * ratio + height / 2).astype(int)
    free[floor_v, floor_u] = False

    pixels = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    clearance = np.minimum(wall, (pixels - .5) * scale)
    valid = clearance >= LANDING_RADIUS_M
    for point in (obstacle_xy, target_xy):
        valid &= np.hypot(x - point[0], y - point[1]) >= MIN_SEPARATION_M
    if not valid.any():
        raise ValueError("No clear landing disk inside the source basket.")

    # Prefer a comfortable reach when two locations have comparable clearance.
    reach_cost = np.hypot(np.maximum(abs(x - center[0]) - .030, 0),
                          np.maximum(abs(y - center[1]) - .065, 0))
    score = np.where(valid, clearance - .2 * reach_cost, -np.inf)
    best = np.unravel_index(score.argmax(), score.shape)
    return np.array([x[best], y[best]])
