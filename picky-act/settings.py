"""Shared SO-101 configuration for generating and running the scene."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CONFIG_PATH = Path(__file__).resolve().with_name("config.json")
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
JOINTS = (*ARM, "gripper")


def read_config():
    try:
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{CONFIG_PATH}: {exc}") from exc
    if not isinstance(config, dict) or not config:
        raise ValueError("config.json must contain a JSON object")
    return config


@dataclass(frozen=True)
class DatasetConfig:
    username: str
    dataset_name: str
    private: bool

    @property
    def repo_id(self):
        return f"{self.username or 'local'}/{self.dataset_name}"

    @property
    def root(self):
        return CONFIG_PATH.parent / "outputs" / self.dataset_name


def load_dataset_config():
    from huggingface_hub.utils import validate_repo_id

    cfg = read_config().get("huggingface", {})
    if type(cfg) is not dict:
        raise ValueError("config.json: huggingface must be an object")
    username = cfg.get("username", "")
    name = cfg.get("dataset_name", "picky-plush")
    private = cfg.get("private", True)
    if not isinstance(username, str) or not isinstance(name, str) or not name.strip():
        raise ValueError("config.json: check huggingface.username and huggingface.dataset_name")
    if type(private) is not bool:
        raise ValueError("config.json: huggingface.private must be true or false")
    config = DatasetConfig(username.strip(), name.strip(), private)
    try:
        validate_repo_id(config.repo_id)
    except ValueError as exc:
        raise ValueError(f"config.json: invalid Hugging Face dataset name. {exc}") from exc
    return config


def load_ready_pose(model):
    """Convert all six named angles from degrees to feasible MuJoCo setpoints."""
    pose = read_config().get("ready_pose_deg")
    if not isinstance(pose, dict) or set(pose) != set(JOINTS):
        raise ValueError(f"config.json: ready_pose_deg must contain exactly {', '.join(JOINTS)}")

    angles = []
    for name in JOINTS:
        value = pose[name]
        field = f"config.json: ready_pose_deg.{name}"
        if type(value) not in (float, int) or not -math.inf < value < math.inf:
            raise ValueError(f"{field} must be a finite number in degrees")
        joint = model.joint(name).range
        ctrl = model.actuator(name).ctrlrange
        low, high = max(joint[0], ctrl[0]), min(joint[1], ctrl[1])
        low_deg, high_deg = math.degrees(low), math.degrees(high)
        # MJCF rounds some limits, e.g. 95 degrees is stored as 1.65806 rad.
        if not low_deg - 0.0005 <= value <= high_deg + 0.0005:
            raise ValueError(f"{field} must be within {low_deg:.2f} to {high_deg:.2f} degrees")
        angles.append(np.clip(math.radians(value), low, high))
    return np.array(angles)


def set_ready_pose(data, angles):
    """Set both state and servo goals without touching the free joints of toys."""
    for name, angle in zip(JOINTS, angles, strict=True):
        data.joint(name).qpos[0] = angle
        data.actuator(name).ctrl[0] = angle
