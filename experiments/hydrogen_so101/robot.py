"""Position IK and contact-based pick and place for the simulated SO-101."""

from collections.abc import Callable

import mujoco
import numpy as np

from evaluation import held_objects
from simulation import HOME

# Pre-bent arm solution, in radians. The last actuator opens the moving jaw.
IK_SEED = np.array([-.1064721, .51173375, -.61329353, .56664408, -.82321947, 0.])
OPEN, CLOSED = .84835, -.15
# Calibration from PickAgent for the offset between gripperframe and the pinch point.
TOOL_OFFSET_M = np.array([.005564, .00086])
STAGE_SECONDS = 3.25


class MotionError(RuntimeError):
    """Cannot continue with this trajectory."""


def solve_position(model: mujoco.MjModel, seed: np.ndarray, target: np.ndarray,
                   yaw: float | None = None) -> np.ndarray:
    """Position IK in metres. Supplying jaw yaw also constrains the wrist to point down."""
    scratch = mujoco.MjData(model)
    scratch.qpos[:6] = seed
    site = model.site("gripperframe").id
    jacobian = np.zeros((3, model.nv))
    lower, upper = model.jnt_range[:5].T
    for _ in range(400):
        mujoco.mj_forward(model, scratch)
        error = target - scratch.site_xpos[site]
        mujoco.mj_jacSite(model, scratch, jacobian, None, site)
        j = jacobian[:, :5]
        tolerance, damping = .003, .005
        if yaw is not None:
            # For this SO-101 MJCF the three pitch joints share an axis. The wrist
            # zero has a fixed 0.04868 rad offset relative to the jaw closing axis.
            q = scratch.qpos
            angular = np.array([np.pi / 2 - sum(q[1:4]), yaw - q[4] + q[0] + .04868])
            error = np.r_[error, .05 * angular]
            j = np.vstack((j, .05 * np.array([[0, 1, 1, 1, 0], [-1, 0, 0, 0, 1]])))
            tolerance, damping = .0004, .0001
        if np.linalg.norm(error) < tolerance:
            return scratch.qpos[:6].copy()
        delta = j.T @ np.linalg.solve(j @ j.T + damping * np.eye(len(error)), error)
        scratch.qpos[:5] = np.clip(scratch.qpos[:5] + np.clip(delta, -.08, .08), lower, upper)
    raise MotionError(f"IK failed for {target.round(4)} m.")


def move_to(model: mujoco.MjModel, data: mujoco.MjData, goal: np.ndarray, stage: str,
            on_step: Callable[[str], None], seconds: float) -> None:
    """Interpolate actuator commands, measuring contacts at every physics step."""
    geom_roots = model.body_rootid[model.geom_bodyid]
    arm = model.body("base").id
    baskets = {model.body(name).id for name in ("source_basket", "delivery_basket")}
    steps = round(seconds / model.opt.timestep)
    start = data.ctrl.copy()
    for i in range(steps):
        # Reserve the last 30% of the stage for the servos and object to settle.
        fraction = min((i + 1) / (steps * .7), 1.)
        data.ctrl[:] = start + (goal - start) * fraction
        mujoco.mj_step(model, data)
        on_step(stage)
        for contact in data.contact:
            a, b = geom_roots[contact.geom1], geom_roots[contact.geom2]
            if (a == arm and b in baskets) or (b == arm and a in baskets):
                raise MotionError(f"{stage}: arm collided with a basket.")



def pick_and_deliver(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    xy_m: np.ndarray,
    target: str,
    on_step: Callable[[str], None] = lambda stage: None,
) -> list[str]:
    """Move via actuator commands only. Never attach a doll or edit its pose."""
    if not (.17 <= xy_m[0] <= .24 and -.085 <= xy_m[1] <= .085):
        raise MotionError("Pick point outside the calibrated workspace.")

    x, y = xy_m + TOOL_OFFSET_M
    dx, dy = data.geom("drop_zone").xpos[:2]
    floor = data.geom("source_floor").xpos[2] + model.geom("source_floor").size[2]
    grip_z = floor + .019773  # Fixed-height 30 mm torso in this scene.
    travel_z, release_z = .13, .085
    stages = [
        ("Approach", (x, y, travel_z), OPEN),
        ("Descend", (x, y, grip_z), OPEN),
        ("Grasp", (x, y, grip_z), CLOSED),
        ("Lift", (x, y, travel_z), CLOSED),
        ("Transfer", (dx, dy, travel_z), CLOSED),
        ("Lower", (dx, dy, release_z), CLOSED),
        ("Release", (dx, dy, release_z), 1.3),
        ("Retract", (dx, dy, travel_z), 1.3),
        ("Home", None, None),
    ]

    seed = IK_SEED
    lifted = []
    for stage, xyz, jaw in stages:
        if xyz is None:
            goal = HOME
        else:
            goal = solve_position(model, seed, np.array(xyz))
            goal[5] = jaw
        move_to(model, data, goal, stage, on_step, STAGE_SECONDS)
        if stage == "Lift":
            lifted = held_objects(model, data)
            if lifted != [target]:
                raise MotionError(f"Lift: expected only {target} held by both jaws, got {lifted}.")
        seed = goal
    return lifted
