"""Run an ACT checkpoint in Picky's MuJoCo environment."""

import argparse
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from sim.camera import (
    ENV_OBSERVATION,
    THIRD_OBSERVATION,
    WRIST_OBSERVATION,
    capture_observation,
    goal_vector,
    observation_renderer,
)
from sim.pile import reset_pile
from sim.robot import CONTROL_FPS, JOINTS, JointPositionControl
from sim.task import TOYS, PickyTask, instruction
from sim.viewer import SceneViewer, use_mjpython

from picky_robot.lerobot_policy import LeRobotInference, load_checkpoint
from picky_robot.settings import load_ready_pose


class ACTInference(LeRobotInference):
    def __init__(self, checkpoint: Path, device: str | None = None):
        checkpoint, config = load_checkpoint(checkpoint, ACTConfig, device)
        # The checkpoint already contains the complete vision backbone.
        config.pretrained_backbone_weights = None
        model = ACTPolicy.from_pretrained(checkpoint, config=config, local_files_only=True, strict=True)
        super().__init__(checkpoint, model)

    @torch.inference_mode()
    def select_action(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        batch = self.prepare_observation(observation)
        # ACT applies its saved action queue or temporal ensemble settings here.
        return self.joint_targets(self.model.select_action(batch))


def run_rollout(policy: ACTInference, *, target: str, seed: int, seconds: int, headless: bool = False) -> str:
    task = PickyTask(ready_pose_loader=load_ready_pose)
    target_id = TOYS.index(target)
    body_id = task.model.body(target).id
    prompt = instruction(target)
    scene_seed = seed
    _start_episode(task, policy, target, scene_seed)

    control = JointPositionControl(task.model)
    joints = [task.model.joint(name).qposadr[0] for name in JOINTS]
    frame_seconds = 1 / CONTROL_FPS
    physics_steps = round(frame_seconds / task.model.opt.timestep)
    if not np.isclose(physics_steps * task.model.opt.timestep, frame_seconds):
        raise ValueError("The physics rate must be an integer multiple of the policy control rate.")

    scene_viewer = SceneViewer(task)
    window_context = nullcontext() if headless else scene_viewer.open()
    with window_context as window, observation_renderer(task.model) as renderer:
        if window is not None:
            scene_viewer.show_status(window, prompt)

        frames = 0
        frame_limit = seconds * CONTROL_FPS
        outcome = None
        while window is None or window.is_running():
            if window is not None and scene_viewer.take_reset_request():
                scene_seed = (scene_seed + 1) % (2**63)
                with window.lock():
                    _start_episode(task, policy, target, scene_seed)
                frames = 0
                outcome = None
                scene_viewer.show_status(window, prompt)

            if outcome is not None:
                if scene_viewer.has_camera_input:
                    scene_viewer.show_status(window, outcome)
                time.sleep(0.05)
                continue

            started = time.monotonic()
            third, wrist, bodies = capture_observation(
                renderer, task.model, task.data, include_bodies=policy.needs_environment_state
            )
            observation = {
                THIRD_OBSERVATION: third,
                WRIST_OBSERVATION: wrist,
                "observation.state": task.data.qpos[joints].astype(np.float32),
            }
            if bodies is not None:
                observation[ENV_OBSERVATION] = goal_vector(bodies, body_id, target_id)
            action = policy.select_action(observation)
            if action.shape != (len(JOINTS),) or not np.isfinite(action).all():
                raise ValueError("Policy must return six finite SO-101 joint targets in radians.")
            if window is not None and not window.is_running():
                break
            if scene_viewer.reset_requested:
                continue
            goal = np.clip(action, control.low, control.high)
            with window.lock() if window is not None else nullcontext():
                for _ in range(physics_steps):
                    control.apply(task.data, goal)
                    if task.step() or task.failure:
                        break

            frames += 1
            if task.delivered:
                result = f"Delivered: {task.delivered}"
            elif task.failure:
                result = f"Failed: {task.failure}"
            elif frames >= frame_limit:
                result = "Time limit reached"
            else:
                result = None
            if result is not None:
                outcome = f"{result} | {task.data.time:.1f} simulated seconds"
                print(outcome, flush=True)
                if window is None:
                    return outcome
            if window is not None:
                scene_viewer.show_status(window, outcome or f"Target: {target} | {task.data.time:.1f}s")
                time.sleep(max(0, frame_seconds - (time.monotonic() - started)))

        if outcome is not None:
            return outcome
        closed = f"Viewer closed | {task.data.time:.1f} simulated seconds"
        print(closed, flush=True)
        return closed


def _start_episode(task, policy, target, seed):
    reset_pile(task, seed)
    task.target = target
    policy.reset(seed)
    print(f"Scene seed: {seed} | target: {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local checkpoint or pretrained_model path")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), help="Override the saved LeRobot device")
    parser.add_argument("--target", choices=TOYS, default="bunny-plush")
    parser.add_argument("--seed", type=int, default=755410315, help="Seed for the pile and the policy")
    parser.add_argument("--seconds", type=int, default=60, help="Limit in simulated seconds")
    parser.add_argument("--headless", action="store_true", help="Use offscreen cameras and skip the viewer")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    if not 0 <= args.seed < 2**63:
        parser.error("--seed must be in the range [0, 2**63)")
    if not args.headless:
        use_mjpython(*sys.argv)

    try:
        policy = ACTInference(args.checkpoint, args.device)
        print(f"Checkpoint: {args.checkpoint}", flush=True)
        run_rollout(policy, target=args.target, seed=args.seed, seconds=args.seconds, headless=args.headless)
    except KeyboardInterrupt:
        print("Picky inference stopped.", file=sys.stderr)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Picky inference failed: {exc}\n")


if __name__ == "__main__":
    main()
