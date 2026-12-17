"""2D diagnostics for Hydrogen runs and scores for simulator-only baselines."""

import cv2
import mujoco
import numpy as np

from camera import Observation, observe
from evaluation import object_kind, object_names


def _mask(image: Observation, ids: np.ndarray) -> np.ndarray:
    if image.segmentation is None:
        raise ValueError("Target metrics require the pile camera's segmentation.")
    geom, kind = image.segmentation.transpose(2, 0, 1)
    return (kind == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(geom, ids)


def _isolated(model: mujoco.MjModel, data: mujoco.MjData, target: str) -> Observation:
    """Render a separate pose copy. Preserve camera, arm, basket and target pose."""
    reference = mujoco.MjData(model)
    reference.qpos[:] = data.qpos
    for i, name in enumerate(object_names(model)):
        if name != target:
            joint = model.body(name).jntadr[0]
            reference.qpos[model.jnt_qposadr[joint]] = 2. + i * .1
    mujoco.mj_forward(model, reference)
    return observe(model, reference, "pile")


def _accessibility(full: np.ndarray, visible: np.ndarray, free: np.ndarray,
                   scale: np.ndarray, radius: float) -> float:
    """Central visibility times best bilateral clearance. Scale is metres per pixel."""
    # Among pixels within 90% of the largest inscribed radius, prefer the centroid.
    distance = cv2.distanceTransform(full.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    candidates = np.argwhere(distance >= .9 * distance.max())
    centroid = np.argwhere(full).mean(axis=0)
    row, col = candidates[np.argmin(np.linalg.norm(candidates - centroid, axis=1))]
    step = scale[row, col]
    if not np.isfinite(step) or step <= 0:
        return 0.
    # Count only exposed floor as free. A 2D projection ignores vertical gaps.
    half_width = min(max(full.shape), int(.025 / step))
    offsets = np.arange(-half_width, half_width + 1)
    y, x = np.ix_(offsets, offsets)
    rows, cols = row + y, col + x
    h, w = full.shape
    valid = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    indices = (rows.clip(0, h - 1), cols.clip(0, w - 1))
    clear = valid & free[indices]
    center = x**2 + y**2 <= (.5 * distance[row, col])**2
    exposed = (valid & visible[indices])[center].mean()
    best = 0.
    for angle in np.deg2rad(np.arange(0, 180, 10)):
        along = step * (x * np.cos(angle) + y * np.sin(angle))
        across = step * (y * np.cos(angle) - x * np.sin(angle))
        pads = (np.abs(np.abs(along) - radius) <= .002) & (np.abs(across) <= .005)
        left, right = pads & (along < 0), pads & (along > 0)
        if left.any() and right.any():
            best = max(best, min(clear[left].mean(), clear[right].mean()))
    return float(exposed * best)


def score_target(model: mujoco.MjModel, data: mujoco.MjData, image: Observation,
                 target: str) -> dict:
    """Compare hypothetical first actions. Zero visible area is outside the study."""
    if image.camera_name != "pile":
        raise ValueError("Expected a pile camera observation.")
    ids = np.flatnonzero(model.geom_bodyid == model.body(target).id)
    visible = _mask(image, ids)
    reference = _isolated(model, data, target)
    full = _mask(reference, ids)
    n, area = int(visible.sum()), int(full.sum())
    visibility = min(1., n / area) if area else 0.
    accessibility = 0.
    if n and area:
        free = _mask(image, np.array([model.geom("source_floor").id]))
        fovy = np.deg2rad(model.camera("pile").fovy[0])
        scale = 2 * reference.depth_m * np.tan(fovy / 2) / full.shape[0]
        radius = .014 if object_kind(target) == "bus" else .017
        accessibility = _accessibility(full, visible, free, scale, radius)
    scores = {"visibility": visibility, "accessibility": accessibility,
              "combined": .4 * visibility + .6 * accessibility}
    policies = {"direct": "pick"}
    policies.update({key: "pick" if value >= .6 else "move_obstacle" for key, value in scores.items()})
    return {**scores, "policies": policies, "visible_pixels": n, "isolated_pixels": area,
            "scorable": n > 0 and area > 0}
