"""Local checkpoint and observation processing shared by LeRobot models."""

from pathlib import Path

import numpy as np
import torch
from lerobot.configs import PreTrainedConfig
from lerobot.policies import PreTrainedPolicy, make_pre_post_processors, prepare_observation_for_inference

from sim.robot import JOINTS


def load_checkpoint[Config: PreTrainedConfig](
    checkpoint: Path, config_class: type[Config], device: str | None
) -> tuple[Path, Config]:
    checkpoint = checkpoint.expanduser()
    if (checkpoint / "pretrained_model").is_dir():
        checkpoint /= "pretrained_model"
    checkpoint = checkpoint.resolve(strict=True)
    if not (checkpoint / "config.json").is_file():
        raise ValueError(f"Expected a LeRobot checkpoint or pretrained_model directory: {checkpoint}")

    overrides = [f"--device={device}"] if device else []
    config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True, cli_overrides=overrides)
    if not isinstance(config, config_class):
        expected = PreTrainedConfig.get_choice_name(config_class)
        raise ValueError(f"Expected model type {expected!r}, got {config.type!r}.")
    if device and config.device != device:
        raise ValueError(f"Requested device {device!r} is unavailable.")
    if config.action_feature is None or tuple(config.action_feature.shape) != (len(JOINTS),):
        raise ValueError(f"Picky requires one target in radians for each SO-101 joint: {', '.join(JOINTS)}")
    return checkpoint, config


class LeRobotInference:
    """Prepare Picky observations and convert LeRobot outputs to SO-101 commands."""

    def __init__(self, checkpoint: Path, model: PreTrainedPolicy, *, allow_missing_images: bool = False):
        self.model = model
        config = model.config
        self.device = torch.device(config.device)
        self.needs_environment_state = config.env_state_feature is not None
        self.image_features = set(config.image_features)
        self.required_features = set(config.input_features or {})
        if allow_missing_images:
            self.required_features -= self.image_features
        self.preprocess, self.postprocess = make_pre_post_processors(
            config,
            pretrained_path=checkpoint,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )

    def reset(self, seed: int) -> None:
        torch.manual_seed(seed)
        self.model.reset()
        self.preprocess.reset()
        self.postprocess.reset()

    def prepare_observation(self, observation: dict[str, np.ndarray], instruction: str | None = None):
        batch = self.preprocess(
            prepare_observation_for_inference(dict(observation), self.device, task=instruction, robot_type="so101")
        )
        missing = self.required_features.difference(batch)
        if missing:
            raise ValueError(f"Checkpoint requires unavailable observations: {', '.join(sorted(missing))}")
        if self.image_features and self.image_features.isdisjoint(batch):
            raise ValueError("Checkpoint camera names do not match Picky's cameras or the saved rename map.")
        return batch

    def joint_targets(self, action: torch.Tensor) -> np.ndarray:
        action = self.postprocess(action)
        if tuple(action.shape) != (1, len(JOINTS)):
            raise ValueError(f"Expected one six-joint action, received shape {tuple(action.shape)}.")
        return action[0].float().cpu().numpy()
