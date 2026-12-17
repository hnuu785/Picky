"""MuJoCo scenes. The pile is sampled once and then settled under gravity."""

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
SCENE = ROOT / "scenes" / "dolls.xml"
HOME = np.array([-1.3, 0, 0, 0, 0, 0])
COLORS = ("blue", "red", "yellow")


def load_scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    data.qpos[:6] = HOME
    data.ctrl[:] = HOME
    mujoco.mj_forward(model, data)
    return model, data


def load_clutter(seed: int, count: int = 20) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Drop a shuffled set of scanned toys into the bin. A seed fixes the entire drop."""
    if count not in (3, 5, 10, 20):
        raise ValueError("Choose 3, 5, 10 or 20 objects.")
    spec = mujoco.MjSpec.from_file(str(ROOT / "scenes" / "clutter.xml"))
    names = [b.name for b in spec.bodies if b.name.startswith("goods_")]
    # Each consecutive group of five includes one of each kind. Include a bus at 3.
    names[2], names[3] = names[3], names[2]
    for name in names[count:]:
        spec.delete(spec.body(name))
    model = spec.compile()
    model.opt.timestep = .0025  # Resolve the thin meshes during the initial drop.
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    for _ in range(10):
        mujoco.mj_resetData(model, data)
        data.qpos[:6] = data.ctrl[:] = HOME
        _drop(model, data, rng, names[:count])
        # Reject only invalid drops (e.g. bouncing over the rim), never a buried target.
        centers = np.array([data.body(name).xipos for name in names[:count]])
        if np.all((centers > [.125, -.116, .004]) & (centers < [.275, .106, .12])):
            data.time = 0.
            return model, data
    raise RuntimeError("Could not settle the requested number of toys in the bin.")


def _drop(model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator,
          names: list[str]) -> None:
    slots = np.array([[x, y] for x in (-.032, .032) for y in (-.035, .035)])
    rng.shuffle(slots)
    for i, name in enumerate(rng.permutation(names)):
        joint = data.joint(f"{name}_joint")
        xy = [.20, -.005] + slots[i % 4] + rng.uniform(-.005, .005, 2)
        joint.qpos[:3] = [*xy, .04 + .068 * (i // 4) + rng.uniform(0., .005)]
        angles = rng.uniform([-np.pi, -.22, -.22], [np.pi, .22, .22])
        mujoco.mju_euler2Quat(joint.qpos[3:], angles, "zyx")

    mujoco.mj_step(model, data, nstep=1200)
    mujoco.mj_forward(model, data)
