"""Local settings for SO-101 teleoperation and dataset recording."""

import json
from dataclasses import dataclass
from pathlib import Path

from sim.robot import ready_pose_from_degrees

CONFIG_PATH = Path(__file__).resolve().with_name("config.json")
ROBOT_CONFIG_PATH = CONFIG_PATH.parent.parent / "robot-config.json"


def read_json_object(path):
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(config, dict) or not config:
        raise ValueError(f"{path.name} must contain a JSON object")
    return config


def read_config():
    return read_json_object(CONFIG_PATH)


def read_robot_config():
    return read_json_object(ROBOT_CONFIG_PATH)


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
    pose = read_robot_config().get("ready_pose_deg")
    return ready_pose_from_degrees(model, pose, "robot-config.json: ready_pose_deg")
