"""Check local LeRobot data offline and optionally exercise both policy interfaces."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import torch

import demonstrations as demos
from settings import load_dataset_config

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

    samples = []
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
        samples.append(row)
    print(f"{label}  target={target}  seed={int(frames['scene_seed'][0])}  task={task}")
    return samples


def check_policies(dataset, samples):
    from lerobot.policies.act import ACTConfig
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.policies.smolvla import SmolVLAConfig, SmolVLAPolicy
    from lerobot.processor import rename_keys
    from lerobot.utils.collate import lerobot_collate_fn

    batch = lerobot_collate_fn(samples)
    common = {"device": "cpu", "chunk_size": CHUNK, "n_action_steps": CHUNK}
    small = {"dim_model": 64, "dim_feedforward": 128, "n_encoder_layers": 1, "n_vae_encoder_layers": 1}
    config = ACTConfig(**common, **small, pretrained_backbone_weights=None)
    act = make_policy(cfg=config, ds_meta=dataset.meta)
    preprocess, _ = make_pre_post_processors(policy_cfg=config, dataset_stats=dataset.meta.stats)
    loss, _ = act(preprocess(batch))
    loss.backward()
    grad = act.model.encoder_env_state_input_proj.weight.grad
    if not torch.isfinite(loss) or grad is None or not torch.isfinite(grad).all():
        raise ValueError("Invalid ACT loss or target projection gradient")
    print("ACT forward and backward passed with random weights")

    # These LeRobot methods need only a config, avoiding any model or tokenizer downloads.
    cameras = {demos.THIRD: "observation.images.camera1", demos.WRIST: "observation.images.camera2"}
    inputs = rename_keys(config.input_features, cameras)
    batch = rename_keys(batch, cameras)
    smol = SimpleNamespace(
        config=SmolVLAConfig(**common, input_features=inputs, output_features=config.output_features)
    )
    smol.config.validate_features()
    images, _ = SmolVLAPolicy.prepare_images(smol, batch)
    state = SmolVLAPolicy.prepare_state(smol, batch)
    action = SmolVLAPolicy.prepare_action(smol, batch)
    if len(images) != 2 or state.shape != (2, 32) or action.shape != (2, CHUNK, 32):
        raise ValueError("Unexpected SmolVLA input shapes")
    print("SmolVLA image, state and action preparation passed. Tokenizer and model not loaded.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path)
    parser.add_argument("--policies", action="store_true", help="Run offline CPU policy checks")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    if args.path is None:
        args.path = load_dataset_config().root
    info = args.path / "meta/info.json"
    if not info.is_file():
        parser.error(f"No local dataset at {args.path}. Save a successful episode first.")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    try:
        if not demos.saved_counts(args.path):
            parser.error("The dataset has no saved frames")
        deltas = {"action": [i / demos.FPS for i in range(CHUNK)]}
        dataset = LeRobotDataset(demos.REPO_ID, root=args.path, video_backend="pyav", delta_timestamps=deltas)
        rows = dataset.hf_dataset.with_format("torch")
        if rows.num_rows != dataset.meta.total_frames:
            parser.error("Hugging Face row count does not match LeRobot metadata")
        print(f"{dataset.num_episodes} episodes, {len(dataset)} Hugging Face rows at {dataset.fps} FPS")
        for i, episode in enumerate(dataset.meta.episodes):
            samples = check_episode(dataset, rows, episode)
            if args.policies and i == 0:
                check_policies(dataset, samples)
    except (IndexError, KeyError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
