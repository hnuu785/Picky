"""Synchronized SO-101 observations and labels for ACT and SmolVLA."""

from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

from settings import JOINTS

DEFAULT_ROOT = Path(__file__).resolve().parent / "outputs" / "picky-plush"
REPO_ID = "local/picky-plush"
FPS = 20
HEIGHT, WIDTH = 480, 640
THIRD = "observation.images.third_cam"
WRIST = "observation.images.wrist_cam"
ENV = "observation.environment_state"

# The order is part of the dataset schema. Never derive IDs from MuJoCo body order.
TOYS = (
    "bunny-plush",
    "dinosaur-plush",
    "elephant-plush",
    "fox-plush",
    "giant-teddy-bear",
    "octopus-plush",
    "panda-plush",
    "patchwork-teddy-bear",
    "penguin-plush",
    "sleepy-cat-plush",
    "unicorn-plush",
    "whale-plush",
)


def instruction(name):
    toy = name.removesuffix("-plush").replace("-", " ")
    return f"Pick up the {toy} and put it in the collection bin."


def features():
    rgb = {"dtype": "video", "shape": (HEIGHT, WIDTH, 3), "names": ["height", "width", "channels"]}
    joints = {"dtype": "float32", "shape": (len(JOINTS),), "names": list(JOINTS)}
    scalar = {"dtype": "int64", "shape": (1,), "names": None}
    bbox = ["xmin", "ymin", "xmax", "ymax"]
    goal = [*bbox, "visible", *TOYS]
    return {
        THIRD: rgb.copy(),
        WRIST: rgb.copy(),
        "observation.state": joints.copy(),
        "action": joints.copy(),
        "applied_ctrl": joints.copy(),
        ENV: {"dtype": "float32", "shape": (len(goal),), "names": goal},
        "target_bbox": {"dtype": "float32", "shape": (4,), "names": bbox},
        "target_id": scalar.copy(),
        "scene_seed": scalar.copy(),
    }


def saved_counts(root):
    """Validate a local recording directory before appending. No Hub fallback."""
    from lerobot.datasets.io_utils import load_episodes, load_info

    counts = Counter()
    if not root.exists():
        return counts
    if not (root / "meta/info.json").is_file():
        raise ValueError(f"{root} already exists without LeRobot metadata. Use a new --dataset-dir.")
    info = load_info(root)
    if info.fps != FPS or info.robot_type != "so101":
        raise ValueError(f"Unexpected robot type or FPS in {root}")
    for key, spec in features().items():
        actual = info.features.get(key, {})
        if any(actual.get(k) != v for k, v in spec.items()):
            raise ValueError(f"Incompatible feature {key} in {root}. Use a new --dataset-dir.")
    if info.total_episodes:
        names = {instruction(name): name for name in TOYS}
        episodes = load_episodes(root)
        if len(episodes) != info.total_episodes:
            raise ValueError(f"Incomplete episode metadata in {root}")
        for tasks in episodes["tasks"]:
            if len(tasks) != 1 or tasks[0] not in names:
                raise ValueError(f"Unexpected task in {root}: {tasks}")
            counts[names[tasks[0]]] += 1
    return counts


def visible_bodies(renderer, model):
    """Per-pixel body IDs for the scene currently loaded into the renderer."""
    renderer.enable_segmentation_rendering()
    try:
        seg = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
    ids, kinds = seg[:, :, 0], seg[:, :, 1]
    valid = (kinds == mj.mjtObj.mjOBJ_GEOM) & (ids >= 0)
    return np.where(valid, model.geom_bodyid[np.where(valid, ids, 0)], -1)


def goal_vector(bodies, body_id, target_id):
    """Visible box in top-left image coordinates, visibility bit and stable target ID."""
    goal = np.zeros(5 + len(TOYS), dtype=np.float32)
    goal[5 + target_id] = 1
    y, x = np.nonzero(bodies == body_id)
    if x.size:
        height, width = bodies.shape
        goal[:5] = (x.min() / width, y.min() / height, (x.max() + 1) / width, (y.max() + 1) / height, 1)
    return goal


def save_success(root, model, target, seed, frames, progress, repo_id=REPO_ID):
    """Replay rigid configurations offscreen. The live viewer's overlays never enter the data."""
    import av
    from lerobot.configs import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if not frames:
        raise ValueError("Cannot save an empty demonstration.")
    av.logging.set_libav_level(av.logging.WARNING)
    camera_options = {
        "repo_id": repo_id,
        "root": root,
        "video_backend": "pyav",
        "streaming_encoding": True,
        "rgb_encoder": RGBEncoderConfig(vcodec="h264", crf=18, preset="veryfast", g=8),
    }
    if root.exists():
        saved_counts(root)
        dataset = LeRobotDataset.resume(**camera_options)
    else:
        dataset = LeRobotDataset.create(**camera_options, features=features(), fps=FPS, robot_type="so101")
    try:
        data = mj.MjData(model)
        target_id = TOYS.index(target)
        body = model.body(target).id
        positions = [model.joint(name).qposadr[0] for name in JOINTS]
        with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
            for n, (qpos, action, ctrl) in enumerate(frames):
                data.qpos[:] = qpos
                mj.mj_forward(model, data)
                renderer.update_scene(data, camera="Third-Cam")
                third = renderer.render()
                goal = goal_vector(visible_bodies(renderer, model), body, target_id)
                renderer.update_scene(data, camera="wrist_cam")
                dataset.add_frame(
                    {
                        THIRD: third,
                        WRIST: renderer.render(),
                        "observation.state": qpos[positions].astype(np.float32),
                        "action": action.astype(np.float32),
                        "applied_ctrl": ctrl.astype(np.float32),
                        ENV: goal,
                        "target_bbox": goal[:4].copy(),
                        "target_id": np.array([target_id], dtype=np.int64),
                        "scene_seed": np.array([seed], dtype=np.int64),
                        "task": instruction(target),
                    }
                )
                progress(n + 1)
        dataset.save_episode(parallel_encoding=False)
        return dataset.meta.total_episodes
    finally:
        if dataset.has_pending_frames():
            dataset.clear_episode_buffer()
        dataset.finalize()
