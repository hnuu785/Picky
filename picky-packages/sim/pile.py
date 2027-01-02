"""Generate stable toy piles for the Picky scene."""

import mujoco as mj
import numpy as np

from .robot import set_ready_pose
from .task import SCENE

# Three columns fit in the L. Offset the upper toys so they bridge the lower ones.
# Coordinates in metres, in the same world frame as the basket in scene.xml.
_COLUMNS = ((-0.051, 0.282), (-0.050, 0.176), (0.051, 0.177))
_TOP = ((0.043, 0.184), (-0.047, 0.254), (-0.025, 0.175))
_SLOTS = 3 * _COLUMNS + _TOP


def _loading_model():
    # Keep temporary guides out of the real model, including its collision BVH.
    spec = mj.MjSpec.from_file(str(SCENE))
    spec.compiler.discardvisual = True
    for geom in spec.geoms:
        if geom.name.startswith(("basket_", "bin_")) and geom.name.endswith(("near", "far", "left", "right")):
            geom.size[2] = geom.pos[2] = 0.33
    return spec.compile()


def _in_basket(task, data):
    model = task.model
    if data.warning.number.any() or not np.isfinite(data.qpos).all():
        return False
    if task.robot in model.body_rootid[model.geom_bodyid[data.contact.geom]]:
        return False
    positions = data.xipos[task.toy_ids]
    inside = np.zeros(len(positions), dtype=bool)
    for name in ("basket_floor", "basket_rear_floor"):
        floor = model.geom(name)
        inside |= np.all(abs(positions[:, :2] - floor.pos[:2]) < floor.size[:2], axis=1)
    return inside.all() and np.all(positions[:, 2] > 0.005)


def _stable_pose(task, trial):
    """Test the actual start, with zero velocities, for three seconds of drift."""
    model = task.model
    for _ in range(3):
        if trial.warning.number.any():
            break
        pose = trial.qpos.copy()
        mj.mj_resetData(model, trial)
        trial.qpos[:] = pose
        set_ready_pose(trial, task.ready_pose)
        mj.mj_forward(model, trial)
        if not _in_basket(task, trial):
            break
        initial = trial.xipos[task.toy_ids].copy()
        mj.mj_step(model, trial, nstep=round(3 / model.opt.timestep))
        mj.mj_forward(model, trial)
        drift = np.linalg.norm(trial.xipos[task.toy_ids] - initial, axis=1)
        if np.all(drift < 0.002) and _in_basket(task, trial):
            return pose
    return None


def randomize_pile(task, rng):
    """After task.reset(), replace only the toy poses. Rejected trials stay private."""
    model = task.model
    loader = _loading_model()
    drop = mj.MjData(loader)
    trial = mj.MjData(model)
    for _ in range(20):
        mj.mj_resetData(loader, drop)
        # Park the arm out of the drop path. Restore the ready pose for final settling.
        set_ready_pose(drop, (1.7, -1.35, 0.4, 1.3, -1.57, 0.7))
        names = rng.permutation(list(task.toys.values()))
        for i, (name, xy) in enumerate(zip(names, _SLOTS, strict=True)):
            pose = drop.joint(f"{name}_free").qpos
            pose[:2] = xy + rng.uniform(-0.004, 0.004, 2)
            pose[2] = 0.10 + 0.12 * (i // 3) + (0.09 if i == len(names) - 1 else 0)
            angles = [rng.uniform(-np.pi, np.pi), rng.uniform(-1.66, -0.2), 0]
            mj.mju_euler2Quat(pose[3:], np.array(angles), "zxy")
        mj.mj_step(loader, drop, nstep=500)
        if drop.warning.number.any() or not np.isfinite(drop.qpos).all():
            continue

        mj.mj_resetData(model, trial)
        trial.qpos[:] = drop.qpos
        set_ready_pose(trial, task.ready_pose)
        mj.mj_step(model, trial, nstep=450)
        stable = _stable_pose(task, trial)
        if stable is None:
            continue

        task.data.qpos[:] = stable
        set_ready_pose(task.data, task.ready_pose)
        mj.mj_forward(model, task.data)
        return
    raise RuntimeError("Could not settle all 12 toys inside the basket. Check ready_pose_deg and retry.")


def reset_pile(task, seed):
    """Reset physics and the ready pose, then generate a pile from the scene seed."""
    task.reset()
    randomize_pile(task, np.random.default_rng(seed))
