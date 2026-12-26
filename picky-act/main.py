"""Open the interactive scene or export the actual MuJoCo camera frames."""

import argparse
import os
import queue
import sys
import time
from pathlib import Path

import mujoco as mj

from task import PickyTask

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


def show(task, initial):
    from mujoco import viewer

    keys = queue.SimpleQueue()
    model, data = task.model, task.data
    with viewer.launch_passive(
        model, data, key_callback=keys.put, show_left_ui=False, show_right_ui=False
    ) as window:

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
        paused = True
        last = time.monotonic()
        remainder = 0.0
        print("Picky ready. V cycles cameras, Esc or F orbits, P pauses/resumes, R resets.", flush=True)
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
                elif key == ord("F"):
                    current = "free"
                    select(current)
                elif key == ord("P"):
                    paused = not paused
                elif key in (ord("R"), 259):  # R or Backspace
                    task.reset()
                    paused = True
            if not paused:
                remainder += min(now - last, 0.05)
                while remainder >= model.opt.timestep:
                    task.step()
                    remainder -= model.opt.timestep
                if task.delivered:
                    paused = True
            last = now
            status = "Paused" if paused else "Running"
            if task.delivered:
                status = "Delivered " + task.delivered
            window.set_texts(
                (
                    None,
                    mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                    f"{current}   /   {status}\nV  camera     F  orbit     P  play/pause     R  reset",
                    None,
                )
            )
            window.sync()
            time.sleep(max(0, (1 / 24 if paused else 1 / 60) - (time.monotonic() - now)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true", help="Save all views to outputs/ and exit")
    parser.add_argument("--camera", choices=(*VIEWS, "free"), default="overview")
    args = parser.parse_args()
    if sys.platform == "darwin" and not args.render and not os.environ.get("MJPYTHON_BIN"):
        launcher = str(Path(sys.executable).with_name("mjpython"))
        os.execv(launcher, [launcher, *sys.argv])
    task = PickyTask()
    if args.render:
        render(task)
    else:
        show(task, args.camera)


if __name__ == "__main__":
    main()
