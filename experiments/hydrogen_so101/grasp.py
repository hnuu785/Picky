"""Grasp planning for a pile of small rigid toys, using the point and local depth."""

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from camera import Observation, unproject
from evaluation import held_objects
from robot import CLOSED, IK_SEED, MotionError, move_to, solve_position
from simulation import HOME


@dataclass(frozen=True)
class Grasp:
    surface_xyz_m: tuple[float, float, float]
    yaw_rad: float
    grip_z_m: float
    opening_rad: float


def _tool_xy(x: float, y: float, yaw: float) -> np.ndarray:
    """Center the gap of the asymmetric jaws on the requested point."""
    return np.array([x, y]) + .0055 * np.array([np.cos(yaw), np.sin(yaw)])


def _clears_walls(model: mujoco.MjModel, x: float, y: float, z: float,
                  yaw: float, opening: float) -> bool:
    """Check the whole arm, including the wrist camera, at the lowest pose."""
    scratch = mujoco.MjData(model)
    try:
        scratch.qpos[:6] = solve_position(model, IK_SEED, np.r_[_tool_xy(x, y, yaw), z], yaw)
    except MotionError:
        return False
    scratch.qpos[5] = opening
    mujoco.mj_forward(model, scratch)
    roots = model.body_rootid[model.geom_bodyid]
    arm, bin_id = model.body("base").id, model.body("source_basket").id
    if any(set(roots[c.geom]) == {arm, bin_id} for c in scratch.contact):
        return False
    # The actuators follow the IK pose with a small tracking error. A nominal
    # clearance of a few micrometres can still hit the rim during descent.
    mount = model.geom("camera_box2").id
    for wall in ("left", "right", "front", "back"):
        geom = model.geom("source_wall_" + wall).id
        if mujoco.mj_geomDistance(model, scratch, mount, geom, .01, None) < .002:
            return False
    return True


def plan_grasp(model: mujoco.MjModel, data: mujoco.MjData, image: Observation,
               point_yx: tuple[float, float], kind: str, *, relocating: bool = False) -> Grasp:
    """Search for a jaw direction with space on both sides of the chosen pixel."""
    x, y, z = unproject(model, data, image, point_yx)
    if not (.14 < x < .26 and -.101 < y < .091):
        raise ValueError("Point too close to the wall for a two-finger grasp.")
    u, v = image.pixel(point_yx)
    camera = model.camera(image.camera_name)
    focal = image.rgb.height / (2 * np.tan(np.deg2rad(camera.fovy[0]) / 2))
    pixels_per_m = focal / image.depth_m[v, u]
    # Sample two fingertip footprints for each candidate axis. Favour the lower
    # clearance of the two sides, so a single obstructed finger penalises a pose.
    angles = np.deg2rad(np.arange(-90, 90, 10))
    radius = .014 if kind == "bus" else .017
    along = np.array([-1, 1])[:, None] * (radius + np.array([-.002, 0, .002]))
    across = np.array([-.005, 0, .005])
    costs = []
    for angle in angles:
        dx = np.cos(angle) * along[:, :, None] - np.sin(angle) * across
        dy = np.sin(angle) * along[:, :, None] + np.cos(angle) * across
        cols = np.rint(u + pixels_per_m * dx).astype(int)
        rows = np.rint(v - pixels_per_m * dy).astype(int)
        gap = image.depth_m[rows, cols] - image.depth_m[v, u]
        clearance = np.clip(gap, -.015, .025).mean(axis=(1, 2))
        costs.append(clearance.min() + .35 * clearance.mean())
    insertion = .006 if kind == "bus" else .009
    if relocating:
        # Avoid catching the target underneath the blocker with both fingertips.
        insertion = min(insertion, .007)
    # The gripperframe sits slightly above the fingertips. Keep the tips clear
    # of the basket floor even when the toy lies on its narrow side.
    grip_z = max(.011, z - insertion)
    opening = .20 if kind == "bus" else .30
    for index in np.argsort(-np.array(costs), kind="stable"):
        axis = float(angles[index])
        # Rotating 180 degrees keeps the same finger axis but moves the
        # wrist camera to the other side, often clearing the opposite wall.
        for yaw in (axis, axis + np.pi if axis < 0 else axis - np.pi):
            if _clears_walls(model, x, y, grip_z, yaw, opening):
                return Grasp((float(x), float(y), float(z)), yaw, float(grip_z), opening)
    raise ValueError("No reachable grasp clears the bin walls.")


def pick_from_pile(model: mujoco.MjModel, data: mujoco.MjData, grasp: Grasp,
                   selected: str, on_step: Callable[[str], None], *,
                   place_xy: np.ndarray | None = None) -> list[str]:
    """Deliver to the exit, or lower a blocker into an empty spot in the same bin."""
    yaw = grasp.yaw_rad
    # SO-101 has one moving jaw. Keep both tips clear of the roof on descent.
    x, y = _tool_xy(*grasp.surface_xyz_m[:2], yaw)
    z = grasp.grip_z_m
    if z >= .068:
        raise ValueError("The selected surface is too high for a vertical approach.")

    # Preflight all waypoints before changing any actuator. Constrain orientation
    # only near the pile so that the five arm joints can reach the high transfer.
    touch = solve_position(model, IK_SEED, np.array([x, y, z]), yaw)
    above = solve_position(model, touch, np.array([x, y, .069]), yaw)
    lift = solve_position(model, above, np.array([x, y, .14]))
    if place_xy is None:
        exit_xy = data.geom("drop_zone").xpos[:2]
        transfer = solve_position(model, lift, np.r_[exit_xy, .14])
        lower = solve_position(model, transfer, np.r_[exit_xy, .075])
    else:
        floor = model.geom("source_floor")
        margin = floor.size[:2] - np.abs(place_xy - data.geom("source_floor").xpos[:2])
        if not np.all(margin >= .026):
            raise ValueError("Relocation must stay inside the source bin.")
        # Place close to the floor to limit bounce. The fixed jaw holds the toy
        # slightly behind gripperframe along the closing axis.
        drop = place_xy + .007 * np.array([np.cos(yaw), np.sin(yaw)])
        lower = solve_position(model, touch, np.r_[drop, .028], yaw)
        align = solve_position(model, lower, np.r_[drop, .069], yaw)
        transfer = solve_position(model, align, np.r_[drop, .14])

    def move(stage: str, goal: np.ndarray, jaw: float, seconds: float = 1.45) -> None:
        command = goal.copy()
        command[5] = jaw
        move_to(model, data, command, stage, on_step, seconds)

    move("Approach", lift, grasp.opening_rad, 2.1)
    move("Align", above, grasp.opening_rad)
    move("Descend", touch, grasp.opening_rad)
    move("Grasp", touch, CLOSED, .8)
    move("Lift", above, CLOSED)
    move("Clear bin", lift, CLOSED)
    held = held_objects(model, data)
    if held == [selected] and place_xy is not None:
        move("Move inside bin", transfer, CLOSED, 1.8)
        move("Align over free space", align, CLOSED)
        move("Lower into bin", lower, CLOSED)
        move("Set down", lower, grasp.opening_rad, .9)
        move("Withdraw jaws", align, grasp.opening_rad)
        move("Retract", transfer, grasp.opening_rad)
    elif held == [selected]:
        move("Transfer", transfer, CLOSED, 2.)
        move("Lower", lower, CLOSED)
        move("Release", lower, .65, .9)
        move("Retract", transfer, .65)
    else:
        if held:
            move("Lower back into bin", above, CLOSED)
            move("Put back", touch, CLOSED)
            move("Open", touch, grasp.opening_rad)
            move("Retract", above, grasp.opening_rad)
        move("Reset jaws", lift, grasp.opening_rad)
    move("Home", HOME, HOME[5], 2.)
    return held
