"""Open the interactive scene or export the actual MuJoCo camera frames."""

import argparse
import os
import queue
import sys
import time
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


def show(task, initial, control=None):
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
        paused = control is None
        last = time.monotonic()
        rate_start = next_frame = last
        samples = 0
        rate = 0
        remainder = 0.0
        last_label = None
        print("Picky ready. 2 toggles wrist view, V cycles cameras, F orbits, P pauses, R resets.", flush=True)
        while window.is_running():
            now = time.monotonic()
            current = (
                "free"
                if window.cam.type != mj.mjtCamera.mjCAMERA_FIXED
                else model.camera(window.cam.fixedcamid).name
            )
            while not keys.empty():
                key = keys.get_nowait()
                if key == ord("V"):
                    current = (
                        VIEWS[(VIEWS.index(current) + 1) % len(VIEWS)] if current in VIEWS else VIEWS[0]
                    )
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
                elif key == ord("P"):
                    paused = not paused
                elif key in (ord("R"), 259):  # R or Backspace
                    task.reset()
                    paused = True
            if not paused:
                if control is not None:
                    control.read()
                    samples += 1
                    now = time.monotonic()
                    if now - rate_start >= 0.5:
                        rate = round(samples / (now - rate_start))
                        rate_start, samples = now, 0
                remainder += min(now - last, 0.05)
                while remainder >= model.opt.timestep:
                    if control is not None:
                        control.apply(data)
                    remainder -= model.opt.timestep
                    if task.step():
                        paused = True
                        break
            if paused:
                remainder = 0.0
                rate_start, samples = now, 0
            last = now
            status = "Paused" if paused else "Running"
            if control is not None:
                status = "SO-101 paused" if paused else f"SO-101 live   {rate} Hz"
            if task.delivered:
                status = "Delivered " + task.delivered
            inset.update(window, data, show_wrist and current != "wrist_cam")
            label = f"{current}   /   {status}"
            if label != last_label:
                window.set_texts(
                    (
                        None,
                        mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                        f"{label}\n2  wrist     V  camera     F  orbit     P  play/pause     R  reset",
                        None,
                    )
                )
                last_label = label
            window.sync()
            now = time.monotonic()
            next_frame = max(now, next_frame + 1 / (24 if paused else 60))
            time.sleep(next_frame - now)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--render", action="store_true", help="Save all views to outputs/ and exit")
    mode.add_argument("--teleop", action="store_true", help="Follow the real SO-101 Leader")
    mode.add_argument(
        "--list-ports", action="store_true", help="List USB serial ports without opening them"
    )
    parser.add_argument("--port", help="Override the Leader serial port in config.json")
    parser.add_argument("--leader-id", help="Override the LeRobot calibration ID in config.json")
    parser.add_argument("--camera", choices=(*VIEWS, "free"))
    args = parser.parse_args()
    if args.list_ports:
        print("\n".join(usb_ports()) or "No USB serial ports found.")
        return
    if (args.port is not None or args.leader_id is not None) and not args.teleop:
        parser.error("--port and --leader-id require --teleop")
    if sys.platform == "darwin" and not args.render and not os.environ.get("MJPYTHON_BIN"):
        launcher = str(Path(sys.executable).with_name("mjpython"))
        os.execv(launcher, [launcher, *sys.argv])
    task = PickyTask()
    if args.render:
        render(task)
    elif args.teleop:
        try:
            port, leader_id = load_leader_config(args.port, args.leader_id)
            with open_leader(port, leader_id) as leader:
                control = Teleop(task.model, leader)
                control.read()
                print("Leader ready. Joint targets (rad):", control.target.round(3), flush=True)
                show(task, args.camera or "Third-Cam", control)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            parser.exit(1, f"SO-101 teleoperation stopped: {exc}\n")
    else:
        show(task, args.camera or "overview")


if __name__ == "__main__":
    main()
