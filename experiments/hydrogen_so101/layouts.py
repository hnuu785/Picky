"""Matched 20-toy scenes for checking whether the policy responds to an obstruction."""

import mujoco
import numpy as np

from simulation import HOME, ROOT


def load_comparison(blocked: bool) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """One unambiguous bus, one movable orca and the same 18 surrounding toys."""
    spec = mujoco.MjSpec.from_file(str(ROOT / "scenes" / "clutter.xml"))
    # Replace the three alternative targets so the task cannot be solved by
    # taking an easier bus. All 20 bodies still have their original free joints.
    for number, kind in [(7, "rhino"), (15, "dragon"), (16, "orca")]:
        body = spec.body(f"goods_{number:02d}_bus")
        body.name = f"goods_{number:02d}_{kind}"
        body.joints[0].name = body.name + "_joint"
        for geom in body.geoms:
            geom.name = geom.name.replace("_bus_", f"_{kind}_")
            geom.meshname = kind + "_model"
            if geom.material:
                geom.material = kind + "_material"

    model = spec.compile()
    model.opt.timestep = .0025
    data = mujoco.MjData(model)
    data.qpos[:6] = data.ctrl[:] = HOME

    def place(name: str, x: float, y: float, z: float, yaw: float = 0., roll: float = 0.) -> None:
        q = data.joint("goods_" + name + "_joint").qpos
        q[:3] = [x, y, z]
        mujoco.mju_euler2Quat(q[3:], np.array([yaw, roll, 0.]), "zyx")

    # Coordinates are in metres. Two central patches are reserved for picking
    # and for replacing a toy within the bin. There is no external staging zone.
    for side, toys in zip((-1, 1), [
        ("03_android", "06_android", "08_orca", "12_orca", "02_dragon",
         "05_rhino", "10_dragon", "07_rhino", "09_rhino"),
        ("14_android", "20_android", "16_orca", "19_orca", "13_dragon",
         "11_rhino", "15_dragon", "18_rhino", "17_dragon"),
    ]):
        edge = .20 + side * .053
        place(toys[0], edge, -.077, .007, .12 * side)
        place(toys[1], edge, .08, .006, -.3 * side)
        place(toys[2], edge + side * .007, -.035, .006, .06 * side)
        place(toys[3], edge + side * .007, .019, .006, -.08 * side)
        place(toys[4], edge - side * .015, -.034, .009, .11 * side)
        place(toys[5], edge - side * .014, .019, .008, -.13 * side)
        place(toys[6], edge, -.015, .048, .43 * side)
        place(toys[7], .20 + side * .014, .079, .008, .09 * side)
        place(toys[8], .20 + side * .024, -.103, .009, np.pi / 2 * side)

    place("04_bus", .191, .020, .013, 0., np.pi / 2)
    if blocked:
        place("01_orca", .20, .020, .020, -np.pi / 2)
    else:
        place("01_orca", .20, -.043, .007, np.pi / 2)

    mujoco.mj_step(model, data, nstep=1200)
    mujoco.mj_forward(model, data)
    data.time = 0.
    return model, data
