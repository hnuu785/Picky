"""Record SO-101 demonstrations in MuJoCo or sync them to Hugging Face."""

import argparse
import shlex
import sys
from pathlib import Path

from picky_robot.settings import load_ready_pose
from picky_robot.teleop import Teleop, load_leader_config, open_leader
from sim.camera import THIRD_CAMERA, VIEWS
from sim.task import PickyTask
from sim.viewer import show, use_mjpython

from .dataset_hub import SYNC_ERRORS, DatasetHub
from .recording import Recording
from .settings import load_dataset_config


def upload_command(root):
    return f"python -m dataset.main --upload --dataset-dir {shlex.quote(str(root))}"


def confirm_upload(hub):
    """Only an explicit yes can publish local recordings or change repository visibility."""
    visibility = "private" if hub.private else "PUBLIC"
    try:
        answer = input(
            f"Upload all pending episodes to Hugging Face {hub.repo_id} "
            f"and set the whole dataset to {visibility}? [y/N] "
        )
    except (EOFError, KeyboardInterrupt, OSError, RuntimeError, ValueError):
        print()
        return False
    return answer.strip().lower() in {"y", "yes"}


def upload_dataset(parser, hub):
    try:
        hub.upload()
    except SYNC_ERRORS as exc:
        parser.exit(
            1,
            f"Hub sync failed: {exc}\nLocal data kept at {hub.root}. Retry with {upload_command(hub.root)}\n",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true", help="Record locally and ask before uploading on exit")
    mode.add_argument("--upload", action="store_true", help="Sync saved episodes without opening a Leader")
    parser.add_argument("--port", help="Override the Leader serial port in robot-config.json")
    parser.add_argument("--leader-id", help="Override the LeRobot calibration ID in robot-config.json")
    parser.add_argument("--camera", choices=(*VIEWS, "free"))
    parser.add_argument("--dataset-dir", type=Path, help="Local dataset (default outputs/<dataset_name>)")
    parser.add_argument("--local-only", action="store_true", help="Record without contacting Hugging Face")
    parser.add_argument("--seed", type=int, help="Seed for random recording scenes and target selection")
    args = parser.parse_args()
    if args.upload and (args.local_only or args.seed is not None):
        parser.error("--local-only and --seed require --record")
    if args.upload and (args.port is not None or args.leader_id is not None):
        parser.error("--port and --leader-id require --record")
    if args.record:
        use_mjpython("-m", "dataset.main", *sys.argv[1:])
    hub = None
    try:
        config = load_dataset_config()
        root = (args.dataset_dir or config.root).expanduser().absolute()
        if args.upload or (config.username and not args.local_only):
            hub = DatasetHub(config, root)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.upload:
        upload_dataset(parser, hub)
        return
    if hub:
        try:
            hub.prepare()
        except SYNC_ERRORS as exc:
            parser.exit(
                1, f"Hub resume failed: {exc}\nCheck hf auth login or use --record --local-only.\n"
            )
    else:
        print(f"Local recording only: {root}", flush=True)

    try:
        task = PickyTask(ready_pose_loader=load_ready_pose)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    try:
        port, leader_id = load_leader_config(args.port, args.leader_id)
        with (
            Recording(task, root, args.seed, config.repo_id) as recording,
            open_leader(port, leader_id) as leader,
        ):
            control = Teleop(task.model, leader)
            print("Match the on-screen goals, then press P to record.", flush=True)
            try:
                show(task, args.camera or THIRD_CAMERA, control, recording)
            except KeyboardInterrupt:
                print("Closing the session.", flush=True)
        # Disconnect the Leader and flush the last successful episode before publishing.
        if hub and recording.counts:
            print(f"Local dataset ({sum(recording.counts.values())} episodes)   {root}")
            if confirm_upload(hub):
                upload_dataset(parser, hub)
            else:
                print(f"Upload skipped. To upload later, run {upload_command(root)}")
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f"SO-101 recording stopped: {exc}\n")


if __name__ == "__main__":
    main()
