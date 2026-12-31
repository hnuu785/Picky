"""Validate Picky recordings offline."""

import argparse
import os
from pathlib import Path

import torch

from . import demonstrations as demos
from .settings import load_dataset_config

CHUNK = 4


def check_episode(dataset, rows, episode):
    """Check all numeric labels and decode both cameras at the episode boundaries."""
    start, n = episode["dataset_from_index"], episode["length"]
    label = f"Episode {episode['episode_index']}"
    frames = rows[start : start + n]
    if n < 1 or not torch.equal(frames["frame_index"], torch.arange(n)):
        raise ValueError(f"{label} has invalid frame indices")
    if not torch.allclose(frames["timestamp"], torch.arange(n) / demos.FPS, atol=1e-4, rtol=0):
        raise ValueError(f"{label} has invalid timestamps for {demos.FPS} FPS")
    for key in ("target_id", "scene_seed", "task_index", "episode_index"):
        if frames[key].unique().numel() != 1:
            raise ValueError(f"{label} has inconsistent {key}")
    for key in ("observation.state", "action", "applied_ctrl"):
        if not torch.isfinite(frames[key]).all():
            raise ValueError(f"{label} has non-finite {key}")

    target = int(frames["target_id"][0])
    env, box = frames[demos.ENV], frames["target_bbox"]
    one_hot = torch.arange(len(demos.TOYS)) == target
    if not one_hot.any() or not (env[:, 5:] == one_hot).all():
        raise ValueError(f"{label} has invalid target encoding")
    task = demos.instruction(demos.TOYS[target])
    if episode["tasks"] != [task]:
        raise ValueError(f"{label} has an incorrect task for target {target}")
    visible = (box[:, :2] < box[:, 2:]).all(dim=1)
    if not torch.equal(env[:, :4], box) or box.min() < 0 or box.max() > 1:
        raise ValueError(f"{label} has invalid normalized target boxes")
    if not torch.equal(env[:, 4], visible) or box[~visible].count_nonzero():
        raise ValueError(f"{label} has inconsistent target visibility")

    for i in (0, n - 1):
        row = dataset[start + i]
        if row["task"] != task or row["episode_index"] != episode["episode_index"]:
            raise ValueError(f"{label} has inconsistent episode or task metadata")
        indices = i + torch.arange(CHUNK)
        expected = frames["action"][indices.clamp_max(n - 1)]
        if not torch.equal(row["action"], expected) or not torch.equal(row["action_is_pad"], indices >= n):
            raise ValueError(f"{label} has invalid action chunk or padding")
        for key in (demos.THIRD, demos.WRIST):
            rgb = row[key]
            if rgb.shape != (3, demos.HEIGHT, demos.WIDTH) or not ((0 <= rgb) & (rgb <= 1)).all():
                raise ValueError(f"Invalid {key} at frame {start + i}")
    print(f"{label}  target={target}  seed={int(frames['scene_seed'][0])}  task={task}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    try:
        root = args.path or load_dataset_config().root
        if not (root / "meta/info.json").is_file():
            raise ValueError(f"No local dataset at {root}. Save a successful episode first.")
        if not demos.saved_counts(root):
            raise ValueError("The dataset has no saved frames")
        deltas = {"action": [i / demos.FPS for i in range(CHUNK)]}
        dataset = LeRobotDataset(demos.REPO_ID, root=root, video_backend="pyav", delta_timestamps=deltas)
        rows = dataset.hf_dataset.with_format("torch")
        if rows.num_rows != dataset.meta.total_frames:
            raise ValueError("Hugging Face row count does not match LeRobot metadata")
        print(f"{dataset.num_episodes} episodes, {len(dataset)} Hugging Face rows at {dataset.fps} FPS")
        for episode in dataset.meta.episodes:
            check_episode(dataset, rows, episode)
    except (IndexError, KeyError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
