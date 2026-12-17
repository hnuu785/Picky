"""Post-motion checks for moving a scanned toy within the source basket."""

import mujoco
import numpy as np

from evaluation import object_names


def _inside_source(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> bool:
    """Check the full toy against the inner box, allowing 0.5 mm of contact compliance."""
    floor, wall = model.geom("source_floor"), model.geom("source_wall_left")
    center = data.geom_xpos[floor.id]
    lower = np.r_[center[:2] - floor.size[:2], center[2] + floor.size[2]]
    upper = np.r_[center[:2] + floor.size[:2], data.geom_xpos[wall.id, 2] + wall.size[2]]
    for geom in np.flatnonzero(model.geom_bodyid == model.body(name).id):
        mesh = model.geom_dataid[geom]
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            return False  # This check is specific to the scanned-object scene.
        first = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[first:first + model.mesh_vertnum[mesh]]
        world = np.einsum("ij,kj->ki", data.geom_xmat[geom].reshape(3, 3), vertices) + data.geom_xpos[geom]
        if not np.all((world >= lower - .0005) & (world <= upper + .0005)):
            return False
    return True


def _supported(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> bool:
    """Trace active contacts to the source floor, including a toy resting on others."""
    floor = model.geom("source_floor").id
    neighbors = {model.body(n).id: set() for n in object_names(model)}
    pending = set()
    for contact in data.contact:
        if contact.efc_address < 0:
            continue
        a, b = model.geom_bodyid[contact.geom]
        if floor in contact.geom:
            pending.add(b if contact.geom1 == floor else a)
        if a in neighbors and b in neighbors:
            neighbors[a].add(b)
            neighbors[b].add(a)
    while pending:
        body = pending.pop()
        if body == model.body(name).id:
            return True
        pending.update(neighbors.pop(body, set()))
    return False


def check_relocation(model: mujoco.MjModel, data: mujoco.MjData, obstacle: str,
                     start_xy: np.ndarray, target: str, destination_xy: np.ndarray) -> dict:
    """Score the final state after release. XY measurements use centres of mass in metres."""
    final = data.body(obstacle).xipos[:2]
    displacement = float(np.linalg.norm(final - start_xy))
    error = float(np.linalg.norm(final - destination_xy))
    separation = float(np.linalg.norm(final - data.body(target).xipos[:2]))
    start = model.body(obstacle).dofadr[0]
    velocity = data.qvel[start:start + 6]
    zone = model.geom("drop_zone")
    exit_xy = data.geom_xpos[zone.id, :2]
    # A second toy over the exit is unsafe even if it has not settled there yet.
    exit_clear = not any(np.all(np.abs(data.body(n).xipos[:2] - exit_xy) <= zone.size[:2])
                         for n in object_names(model))
    checks = {
        "obstacle_inside": _inside_source(model, data, obstacle),
        "target_inside": _inside_source(model, data, target),
        "settled": bool(np.linalg.norm(velocity[:3]) < .01 and np.linalg.norm(velocity[3:]) < .5
                        and _supported(model, data, obstacle)),
        "moved": displacement >= .035,
        "near_destination": error <= .035,
        "separated": separation >= .040,
        "exit_clear": exit_clear,
    }
    return {
        "success": all(checks.values()), "checks": checks,
        "start_xy_m": np.asarray(start_xy).tolist(), "final_xy_m": final.tolist(),
        "destination_xy_m": np.asarray(destination_xy).tolist(),
        "displacement_m": displacement, "destination_error_m": error, "separation_m": separation,
    }
