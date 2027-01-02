"""Run Astranomy-style Direct Policy in Picky's MuJoCo scene."""

import argparse
import asyncio
import json
import math
import os
import sys
import time
from collections import deque
from contextlib import nullcontext
from pathlib import Path
from secrets import randbits

import httpx
import mujoco as mj
import numpy as np
from dotenv import load_dotenv
from sim.camera import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    THIRD_CAMERA,
    WRIST_CAMERA,
    capture_observation,
    observation_renderer,
)
from sim.pile import reset_pile
from sim.robot import CONTROL_FPS, JointPositionControl
from sim.task import TOYS, PickyTask, instruction
from sim.viewer import SceneViewer, use_mjpython

from direct_policy import MAX_ACTIONS, MIN_ACTIONS, MODEL, REASONING_EFFORT, DirectPolicy, image_input
from kinematics import EEF_SITE, EndEffectorControl, quaternion
from picky_robot.settings import load_ready_pose

OBSERVATION_OFFSETS = (14, 7, 0)
WAYPOINT_CONTROL_STEPS = 4
ARM_SPEED_DEG_S = 90.0
GRIPPER_SPEED_DEG_S = 120.0


def policy_instructions(task: PickyTask) -> str:
    model = task.model
    bin_center = model.geom("bin_floor").pos[:2].round(4).tolist()
    return f"""Control a simulated SO-101 arm to do the requested pick-and-place task.
Return exactly one emit_eef_actions call with {MIN_ACTIONS} to {MAX_ACTIONS} successive actions.
Each action is the absolute pose of the {EEF_SITE} site near the jaw tips, in the MuJoCo
world frame. Use x, y, z in metres and a unit quaternion in wxyz order. World +Z is up,
world +Y goes roughly from the robot base toward the pile, and the tabletop is at z=0.
The site's local +X points along the fingers toward their tips, and local Z is across
the jaw opening. The arm has five pose axes, so IK prioritizes translation and tracks
orientation as closely as possible. Report gripper closure from 0 (open) to 1 (closed).
Each waypoint takes {WAYPOINT_CONTROL_STEPS / CONTROL_FPS:.2f} seconds over
{WAYPOINT_CONTROL_STEPS} control steps at {CONTROL_FPS} Hz. Start near the measured pose
and use increments of about 0.01 m or less per waypoint. Allow about one second for
a full gripper opening or closing by repeating the pose and closure while the jaws move.
Open before approach, align with an exposed part of the toy, close on it, lift clear of
nearby toys, and open over the placement area for that toy.
The collection bin center is world XY {bin_center} and its rim is at z={task.bin_top:.3f} m.
Each snapshot has a Third-Cam overhead image followed by a wrist_cam image. Camera
axes are given in world coordinates. For a relative point with camera coordinates
(X right, Y up, Z back), normalized pixel (u,v) is
(0.5 + fx_norm * X / -Z, 0.5 - fy_norm * Y / -Z). Estimate depth from the scene and
use the latest views and measured jaw-tip positions to correct motion. The older
snapshots show recent movement. Plan only the next chunk from the provided state."""


def snapshot_content(renderer, model: mj.MjModel, data: mj.MjData, offset: int) -> list[dict]:
    third, wrist, _ = capture_observation(renderer, model, data, include_bodies=False)
    cameras = {}
    for name in (THIRD_CAMERA, WRIST_CAMERA):
        camera = data.cam(name)
        fy = 0.5 / math.tan(math.radians(model.cam(name).fovy[0]) / 2)
        right, up, back = camera.xmat.reshape(3, 3).T
        cameras[name] = {
            "position": camera.xpos.round(5).tolist(),
            "right": right.round(5).tolist(),
            "up": up.round(5).tolist(),
            "back": back.round(5).tolist(),
            "fx_norm": round(fy * CAMERA_HEIGHT / CAMERA_WIDTH, 5),
            "fy_norm": round(fy, 5),
        }
    site = data.site(EEF_SITE)
    state = {
        "steps_ago": offset,
        "gripper_xyz": site.xpos.round(5).tolist(),
        "gripper_quaternion_wxyz": quaternion(site.xmat).round(5).tolist(),
        "gripper_joint_radians": round(float(data.joint("gripper").qpos[0]), 5),
        "fixed_jaw_tip_xyz": data.geom("fixed_jaw_sph_tip1").xpos.round(5).tolist(),
        "moving_jaw_tip_xyz": data.geom("moving_jaw_sph_tip1").xpos.round(5).tolist(),
        "cameras": cameras,
    }
    return [{"type": "input_text", "text": json.dumps(state)}, image_input(third), image_input(wrist)]


async def run_episode(
    task: PickyTask,
    renderer,
    policy: DirectPolicy,
    seed: int,
    target: str,
    seconds: int,
    max_calls: int,
    viewer: SceneViewer,
    window,
) -> str:
    model, data = task.model, task.data
    frame_seconds = 1 / CONTROL_FPS
    physics_steps = round(frame_seconds / model.opt.timestep)
    if not math.isclose(physics_steps * model.opt.timestep, frame_seconds):
        raise ValueError("The physics rate must be an integer multiple of the policy control rate.")

    with window.lock() if window is not None else nullcontext():
        reset_pile(task, seed)
        task.target = target
    print(f"Model: {MODEL} | reasoning: {REASONING_EFFORT} | seed: {seed} | target: {target}", flush=True)

    joints = JointPositionControl(
        model,
        arm_speed_rad_s=math.radians(ARM_SPEED_DEG_S),
        gripper_speed_rad_s=math.radians(GRIPPER_SPEED_DEG_S),
    )
    controller = EndEffectorControl(model, joints)
    snapshot = mj.MjData(model)
    history = deque([data.qpos.copy()], maxlen=max(OBSERVATION_OFFSETS) + 1)
    instructions = policy_instructions(task)
    task_instruction = (
        f"{instruction(target)} "
        "If another toy blocks the approach or grasp, first move the obstructing toy aside "
        "and check the next observation before grasping the requested toy. "
        "Place only the requested toy in the collection bin."
    )
    frame_limit = seconds * CONTROL_FPS
    frames = 0
    for call in range(1, max_calls + 1):
        if window is not None and not window.is_running():
            return "Viewer closed"
        if viewer.reset_requested:
            return "Reset requested"
        content = [{"type": "input_text", "text": task_instruction}]
        for offset in OBSERVATION_OFFSETS:
            if offset < len(history):
                snapshot.qpos[:] = history[-1 - offset]
                mj.mj_forward(model, snapshot)
                content.extend(snapshot_content(renderer, model, snapshot, offset))

        print(f"Call {call}/{max_calls} at {data.time:.2f}s simulated", flush=True)
        started = time.monotonic()
        request = asyncio.create_task(policy.select_actions(instructions, content))
        try:
            while window is not None and not request.done():
                if not window.is_running():
                    return "Viewer closed"
                if viewer.reset_requested:
                    return "Reset requested"
                elapsed = time.monotonic() - started
                viewer.show_status(
                    window,
                    f"{target} | {data.time:.2f}s simulated",
                    activity=f"Astra thinking...  {elapsed:.1f}s\nAction chunk {call}/{max_calls}",
                )
                await asyncio.wait((request,), timeout=0.1)
            actions, usage = await request
        finally:
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
        latency = time.monotonic() - started
        print(
            f"  {len(actions)} actions | {latency:.2f}s | "
            f"tokens in/out: {usage.get('input_tokens', '?')}/{usage.get('output_tokens', '?')}",
            flush=True,
        )
        for action in actions:
            with window.lock() if window is not None else nullcontext():
                goal = controller.target_joints(data, action)
                start = data.ctrl[joints.indices]
            for step in range(1, WAYPOINT_CONTROL_STEPS + 1):
                if window is not None and not window.is_running():
                    return "Viewer closed"
                if viewer.reset_requested:
                    return "Reset requested"
                started = time.monotonic()
                frame_goal = start + (goal - start) * (step / WAYPOINT_CONTROL_STEPS)
                with window.lock() if window is not None else nullcontext():
                    for _ in range(physics_steps):
                        joints.apply(data, frame_goal)
                        if task.step() or task.failure:
                            break
                    history.append(data.qpos.copy())
                frames += 1
                if task.delivered:
                    return f"Delivered: {task.delivered}"
                if task.failure:
                    return f"Failed: {task.failure}"
                if frames >= frame_limit:
                    return "Time limit reached"
                if window is not None:
                    viewer.show_status(
                        window,
                        f"{target} | {data.time:.2f}s simulated",
                        activity=f"Executing action chunk {call}/{max_calls}",
                    )
                    await asyncio.sleep(max(0, frame_seconds - (time.monotonic() - started)))

    return "API call limit reached"


async def run_rollout(policy: DirectPolicy, *, seed: int, target: str, seconds: int, max_calls: int, headless: bool):
    task = PickyTask(ready_pose_loader=load_ready_pose)
    viewer = SceneViewer(task)
    window_context = nullcontext() if headless else viewer.open()
    with window_context as window, observation_renderer(task.model) as renderer:
        while window is None or window.is_running():
            result = await run_episode(task, renderer, policy, seed, target, seconds, max_calls, viewer, window)
            outcome = f"{result} | {task.data.time:.2f}s simulated"
            print(outcome, flush=True)
            if window is None or not window.is_running():
                return outcome
            viewer.show_status(window, outcome)
            while window.is_running() and not viewer.take_reset_request():
                if viewer.has_camera_input:
                    viewer.show_status(window, outcome)
                await asyncio.sleep(0.05)
            seed = (seed + 1) % (2**63)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TOYS, default="bunny-plush")
    parser.add_argument("--seed", type=int, help="Seed for the MuJoCo toy pile (random if omitted)")
    parser.add_argument("--seconds", type=int, default=60, help="Limit in simulated seconds")
    parser.add_argument("--max-calls", type=int, default=40, help="Maximum model requests per episode")
    parser.add_argument("--headless", action="store_true", help="Render observations without opening the viewer")
    args = parser.parse_args()
    if args.seconds < 1 or args.max_calls < 1:
        parser.error("--seconds and --max-calls must be positive")
    if args.seed is not None and not 0 <= args.seed < 2**63:
        parser.error("--seed must be in the range [0, 2**63)")

    load_dotenv(Path(__file__).resolve().parents[3] / ".env")
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        parser.error("Set OPENAI_API_KEY in the project .env or in your shell.")
    if not args.headless:
        use_mjpython(*sys.argv)

    seed = randbits(63) if args.seed is None else args.seed
    try:
        async with httpx.AsyncClient(
            base_url="https://api.openai.com",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=120,
        ) as client:
            await run_rollout(
                DirectPolicy(client), seed=seed, target=args.target, seconds=args.seconds,
                max_calls=args.max_calls, headless=args.headless,
            )
    except (httpx.RequestError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Picky inference failed: {exc}\n")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Picky inference stopped.", file=sys.stderr)
        raise SystemExit(130) from None
