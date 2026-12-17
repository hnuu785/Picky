"""Simulation-only policy comparisons, independent of the live Hydrogen path."""

import cv2
import numpy as np

from agent import Action
from evaluation import object_kind, object_names
from metrics import _isolated, _mask, score_target

RULES = ("direct", "visibility", "accessibility", "combined")


def _point(mask: np.ndarray) -> tuple[float, float]:
    """Choose a visible pixel nearest the silhouette centroid."""
    pixels = np.argwhere(mask)
    nearest = pixels[np.argmin(np.linalg.norm(pixels - pixels.mean(axis=0), axis=1))]
    return tuple((nearest + .5) * 1000 / mask.shape)


def choose_baseline(model, data, image, kind: str, policy: str, previous: str | None) -> Action:
    """Oracle masks provide an explicit control condition for studying action selection."""
    masks = {}
    for name in object_names(model):
        ids = np.flatnonzero(model.geom_bodyid == model.body(name).id)
        mask = _mask(image, ids)
        if mask.any():
            masks[name] = mask
    matches = [n for n in masks if object_kind(n) == kind and (not previous or n == previous)]
    if not matches:
        return Action("stop", None, None, None, None, "No visible target.")
    target = max(matches, key=lambda name: masks[name].sum())
    point = _point(masks[target])
    scores = score_target(model, data, image, target)
    if previous or scores["policies"][policy] == "pick":
        return Action("pick", kind, point, None, None, f"{policy} simulation baseline")

    # Rank overlap with the isolated silhouette, then proximity to its boundary.
    ids = np.flatnonzero(model.geom_bodyid == model.body(target).id)
    full = _mask(_isolated(model, data, target), ids)
    nearby = cv2.dilate(full.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)
    overlap = {name: int((mask & full).sum()) + .05 * int((mask & nearby).sum())
               for name, mask in masks.items() if name != target}
    if not overlap or max(overlap.values()) == 0:
        return Action("stop", None, None, None, None, "No identifiable obstruction.")
    blocker = max(overlap, key=overlap.get)
    return Action("move_obstacle", kind, point, object_kind(blocker), _point(masks[blocker]),
                  f"{policy} simulation baseline")
