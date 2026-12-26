"""Open the interactive scene or export the actual MuJoCo camera frames."""

import argparse
import os
import queue
import shlex
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import mujoco as mj

from task import PickyTask
from teleop import Teleop, load_leader_config, open_leader, usb_ports
from wrist_view import WristInset

VIEWS = ("overview", "Third-Cam", "wrist_cam", "basket_view", "workcell")
OUTPUT = Path(__file__).resolve().parent / "outputs"


def render(task):
    from PIL import Image

    OUTPUT.mkdir(exist_ok=True)
    with mj.Renderer(task.model, height=1200, width=1600) as renderer:
        for view in VIEWS:
            renderer.update_scene(task.data, camera=view)
            path = OUTPUT / f"{view}.png"
            Image.fromarray(renderer.render()).save(path)
            print(path)


def show(task, initial, control=None, recording=None):
    from mujoco import viewer

    keys = queue.SimpleQueue()
    model, data = task.model, task.data
    with (
        viewer.launch_passive(
            model, data, key_callback=keys.put, show_left_ui=False, show_right_ui=False
        ) as window,
        WristInset(model) as inset,
    ):
        show_wrist = initial == "Third-Cam"

        def select(name):
            with window.lock():
                if name == "free":
                    window.cam.type = mj.mjtCamera.mjCAMERA_FREE
                    window.cam.lookat[:] = [0, 0.14, 0.14]
                    window.cam.distance = 0.72
                    window.cam.azimuth, window.cam.elevation = 48, -40
                else:
                    window.cam.type = mj.mjtCamera.mjCAMERA_FIXED
                    window.cam.fixedcamid = model.camera(name).id

        select(initial)
        initial_mode = "align" if control is not None else "paused"
        mode = initial_mode
        reset_error = None
        last = time.monotonic()
        rate_start = next_frame = last
        samples = 0
        rate = 0
        remainder = 0.0
        last_label = None
        print(
            "Picky ready. 2 toggles wrist view, V cycles cameras, F orbits, P starts/pauses, R resets.",
            flush=True,
        )
        while window.is_running():
            if recording:
                recording.poll()
            now = time.monotonic()
            current = (
                "free"
                if window.cam.type != mj.mjtCamera.mjCAMERA_FIXED
                else model.camera(window.cam.fixedcamid).name
            )
            while not keys.empty():
                key = keys.get_nowait()
                if key == ord("V"):
                    current = VIEWS[(VIEWS.index(current) + 1) % len(VIEWS)] if current in VIEWS else VIEWS[0]
                    select(current)
                elif key == ord("2"):
                    if current == "wrist_cam":
                        current = "Third-Cam"
                        select(current)
                        show_wrist = True
                    else:
                        show_wrist = not show_wrist
                elif key == ord("F"):
                    current = "free"
                    select(current)
                elif key == ord("P") and not (task.delivered or task.failure or reset_error):
                    mode = "paused" if mode == "running" else "running"
                    if mode == "running":
                        rate_start = last = now
                elif key in (ord("R"), 259):  # R or Backspace
                    try:
                        if recording:
                            recording.reset()
                        else:
                            task.reset()
                        inset.update(window, data, False)
                    except (OSError, RuntimeError, ValueError) as exc:
                        reset_error = str(exc)
                        print(f"Reset failed: {exc}", file=sys.stderr, flush=True)
                        mode = "paused"
                    else:
                        reset_error = None
                        mode = initial_mode
                        rate = 0
            if control is not None and mode in ("align", "running"):
                control.read()
                now = time.monotonic()
            if mode == "running":
                if control is not None:
                    samples += 1
                    if now - rate_start >= 0.5:
                        rate = round(samples / (now - rate_start))
                        rate_start, samples = now, 0
                remainder += min(now - last, 0.05)
                while remainder >= model.opt.timestep:
                    remainder -= model.opt.timestep
                    if recording:
                        finished = recording.step(control)
                    else:
                        if control is not None:
                            control.apply(data)
                        finished = task.step()
                    if finished:
                        mode = "paused"
                        break
            if mode != "running":
                remainder = 0.0
                rate_start, samples = now, 0
            last = now
            guide = None
            if reset_error:
                status = "Fix config.json and press R"
                guide = (reset_error, None)
            elif recording:
                status = recording.label(mode)
                if mode == "align":
                    guide = control.alignment_text(task.ready_pose)
            elif task.delivered:
                status = "Delivered " + task.delivered
            elif mode == "align":
                status = "Match Leader to Goal, then press P"
                guide = control.alignment_text(task.ready_pose)
            elif mode == "paused":
                status = "Paused"
            else:
                status = f"SO-101 live   {rate} Hz" if control is not None else "Running"
            if recording:
                recording.mark_target(window, current == "Third-Cam" and not reset_error)
            inset.update(window, data, show_wrist and current != "wrist_cam")
            label = f"{current}   /   {status}"
            shortcuts = "2  wrist     V  camera     F  orbit"
            if not recording:
                shortcuts += "     P  play/pause     R  reset"
            elif mode == "align":
                shortcuts += "     R  new scene"
            if (label, guide) != last_label:
                texts = [
                    (
                        None,
                        mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                        f"{label}\n{shortcuts}",
                        None,
                    )
                ]
                if guide:
                    texts.append((None, mj.mjtGridPos.mjGRID_TOPLEFT, *guide))
                window.set_texts(texts)
                last_label = label, guide
            window.sync()
            now = time.monotonic()
            next_frame = max(now, next_frame + 1 / (60 if mode == "running" else 24))
            time.sleep(next_frame - now)


def upload_command(root):
    return f"python main.py --upload --dataset-dir {shlex.quote(str(root))}"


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
    from dataset_hub import SYNC_ERRORS

    try:
        hub.upload()
    except SYNC_ERRORS as exc:
        parser.exit(
            1,
            f"Hub sync failed: {exc}\nLocal data kept at {hub.root}. Retry with {upload_command(hub.root)}\n",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--render", action="store_true", help="Save all views to outputs/ and exit")
    mode.add_argument("--teleop", action="store_true", help="Follow the real SO-101 Leader")
    mode.add_argument("--record", action="store_true", help="Record locally and ask before uploading on exit")
    mode.add_argument(
        "--upload", action="store_true", help="Sync saved episodes to Hugging Face without a Leader"
    )
    mode.add_argument("--list-ports", action="store_true", help="List USB serial ports without opening them")
    parser.add_argument("--port", help="Override the Leader serial port in config.json")
    parser.add_argument("--leader-id", help="Override the LeRobot calibration ID in config.json")
    parser.add_argument("--camera", choices=(*VIEWS, "free"))
    parser.add_argument("--dataset-dir", type=Path, help="Local dataset (default outputs/<dataset_name>)")
    parser.add_argument("--local-only", action="store_true", help="Record without contacting Hugging Face")
    parser.add_argument("--seed", type=int, help="Seed for random recording scenes and target selection")
    args = parser.parse_args()
    if args.dataset_dir is not None and not (args.record or args.upload):
        parser.error("--dataset-dir requires --record or --upload")
    if (args.seed is not None or args.local_only) and not args.record:
        parser.error("--local-only and --seed require --record")
    if (args.port is not None or args.leader_id is not None) and not (args.teleop or args.record):
        parser.error("--port and --leader-id require --teleop or --record")
    if args.list_ports:
        print("\n".join(usb_ports()) or "No USB serial ports found.")
        return
    if sys.platform == "darwin" and not (args.render or args.upload) and not os.environ.get("MJPYTHON_BIN"):
        launcher = str(Path(sys.executable).with_name("mjpython"))
        os.execv(launcher, [launcher, *sys.argv])
    hub = None
    if args.record or args.upload:
        from dataset_hub import SYNC_ERRORS, DatasetHub
        from settings import load_dataset_config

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
        task = PickyTask()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.render:
        render(task)
    elif args.teleop or args.record:
        try:
            port, leader_id = load_leader_config(args.port, args.leader_id)
            session = nullcontext()
            if args.record:
                from recording import Recording

                session = Recording(task, root, args.seed, config.repo_id)
            with session as recording, open_leader(port, leader_id) as leader:
                control = Teleop(task.model, leader)
                print(
                    "Match the on-screen goals, then press P to " + ("record." if recording else "follow."),
                    flush=True,
                )
                try:
                    show(task, args.camera or "Third-Cam", control, recording)
                except KeyboardInterrupt:
                    print("Closing the session.", flush=True)
            # Both the serial connection and the last asynchronous writer are closed here.
            if hub and recording.counts:
                print(f"Local dataset ({sum(recording.counts.values())} episodes)   {hub.root}")
                if confirm_upload(hub):
                    upload_dataset(parser, hub)
                else:
                    print(f"Upload skipped. To upload later, run {upload_command(hub.root)}")
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            parser.exit(1, f"SO-101 teleoperation stopped: {exc}\n")
    else:
        show(task, args.camera or "overview")


if __name__ == "__main__":
    main()
