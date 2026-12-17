"""Measure the physical outcome independently of the model's predictions."""

import re

import mujoco
import numpy as np

from simulation import COLORS


def _single_label(instruction: str, patterns: dict[str, str]) -> str | None:
    """Use --expect when a positional reference or exclusion could change the answer."""
    if re.search(r"말고|빼고|아닌|제외|옆|가까|\b(not|except|near|beside)\b", instruction, re.I):
        return None
    matches = [key for key, pattern in patterns.items() if re.search(pattern, instruction, re.I)]
    return matches[0] if len(matches) == 1 else None


def explicit_color(instruction: str) -> str | None:
    return _single_label(instruction, {
        "blue": r"파란|파랑|파랗|푸른|\bblue\b",
        "red": r"빨간|빨강|붉은|\bred\b",
        "yellow": r"노란|노랑|노랗|\byellow\b",
    })


def explicit_kind(instruction: str) -> str | None:
    return _single_label(instruction, {
        "bus": r"버스|\bbus\b",
        "orca": r"범고래|\b(orca|killer whale)\b",
        "rhino": r"코뿔소|\brhino(ceros)?\b",
        "android": r"안드로이드|\bandroid\b",
        "dragon": r"드래곤|(?<![가-힣])용|\bdragon\b",
    })


def object_names(model: mujoco.MjModel) -> list[str]:
    """Keep instance IDs so selecting one bus and delivering another is detectable."""
    goods = [model.body(i).name for i in range(model.nbody) if model.body(i).name.startswith("goods_")]
    return goods or list(COLORS)


def object_kind(name: str) -> str:
    return name.rsplit("_", 1)[-1]


def held_objects(model: mujoco.MjModel, data: mujoco.MjData) -> list[str]:
    """Count objects lifted clear of their support and contacting both jaws."""
    jaws = {model.body(name).id for name in ("gripper", "moving_jaw_so101_v1")}
    names = object_names(model)
    touches = {model.body(name).id: set() for name in names}
    for contact in data.contact:
        if contact.efc_address < 0:
            continue
        a, b = model.geom_bodyid[[contact.geom1, contact.geom2]]
        if a in touches:
            touches[a].add(b)
        if b in touches:
            touches[b].add(a)
    return [name for name in names
            if data.body(name).xpos[2] > .05 and touches[model.body(name).id] == jaws]


def _fits_exit(model: mujoco.MjModel, data: mujoco.MjData, body_id: int) -> bool:
    """Test the full footprint against the rectangular exit and check for rest."""
    zone = model.geom("drop_zone")
    center = data.geom_xpos[zone.id]
    start = model.body_dofadr[body_id]
    velocity = data.qvel[start:start + 6]  # Free joint, m/s followed by rad/s.
    if not (np.linalg.norm(velocity[:3]) < .01 and np.linalg.norm(velocity[3:]) < .5):
        return False

    for geom in np.flatnonzero(model.geom_bodyid == body_id):
        size = model.geom_size[geom]
        rotation = data.geom_xmat[geom].reshape(3, 3)
        kind = model.geom_type[geom]
        pos = data.geom_xpos[geom]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = model.geom_dataid[geom]
            first = model.mesh_vertadr[mesh_id]
            vertices = model.mesh_vert[first:first + model.mesh_vertnum[mesh_id]]
            world = np.einsum("ij,kj->ki", rotation, vertices) + pos
            low, high = world.min(axis=0), world.max(axis=0)
        else:
            if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                extent = size[0] + size[1] * np.abs(rotation[:, 2])
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                extent = np.full(3, size[0])
            else:  # Rectangular torso.
                extent = np.abs(rotation) @ size
            low, high = pos - extent, pos + extent
        if not (low[2] >= center[2] + zone.size[2] - .004 and
                np.all(low[:2] >= center[:2] - zone.size[:2]) and
                np.all(high[:2] <= center[:2] + zone.size[:2])):
            return False
    return True


def delivered_objects(model: mujoco.MjModel, data: mujoco.MjData) -> list[str]:
    """A delivery must rest on the exit floor. Count stacked extras as well."""
    floor = model.geom("drop_zone").id
    names = object_names(model)
    touching = {model.body(name).id: set() for name in names}
    supported = set()
    for contact in data.contact:
        if contact.efc_address < 0:
            continue
        a, b = model.geom_bodyid[[contact.geom1, contact.geom2]]
        if floor in (contact.geom1, contact.geom2):
            supported.add(b if contact.geom1 == floor else a)
        if a in touching and b in touching:
            touching[a].add(b)
            touching[b].add(a)

    # A second item can rest on the first without touching the floor directly.
    settled = set()
    while supported:
        body = supported.pop()
        if body in touching and body not in settled and _fits_exit(model, data, body):
            settled.add(body)
            supported.update(touching[body] - settled)
    return [name for name in names if model.body(name).id in settled]


def inside_exit(model: mujoco.MjModel, data: mujoco.MjData, color: str) -> bool:
    return color in delivered_objects(model, data)


# Existing callers use the Phase 1 and 2 names.
lifted_dolls = held_objects
delivered_dolls = delivered_objects
