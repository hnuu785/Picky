"""Shared settings for the SO-101 workcell."""

import json
from pathlib import Path

from sim.robot import ready_pose_from_degrees

ROBOT_CONFIG_PATH = Path(__file__).resolve().with_name("robot-config.json")


def read_robot_config():
    path = ROBOT_CONFIG_PATH
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(config, dict) or not config:
        raise ValueError(f"{path.name} must contain a JSON object")
    return config


def load_ready_pose(model):
    pose = read_robot_config().get("ready_pose_deg")
    return ready_pose_from_degrees(model, pose, "robot-config.json: ready_pose_deg")
