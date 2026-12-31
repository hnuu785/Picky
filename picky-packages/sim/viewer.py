"""Interactive MuJoCo viewer and camera exports shared by the Picky tools."""

import os
import queue
import sys
import time
from pathlib import Path

import mujoco as mj

from .camera import THIRD_CAMERA, VIEWS, WRIST_CAMERA, draw_target_marker, render_views, select_view
from .wrist_view import WristInset


def use_mjpython(*args):
    """On macOS, reopen a viewer entry point with MuJoCo’s Python launcher."""
    if sys.platform == "darwin" and not os.environ.get("MJPYTHON_BIN"):
        launcher = str(Path(sys.executable).with_name("mjpython"))
        os.execv(launcher, [launcher, *args])


def render(task, output):
    from PIL import Image

    output.mkdir(exist_ok=True)
    for view, image in render_views(task.model, task.data):
        path = output / f"{view}.png"
        Image.fromarray(image).save(path)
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
        show_wrist = initial == THIRD_CAMERA

        def select(name):
            with window.lock():
                select_view(window.cam, model, name)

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
                    if current == WRIST_CAMERA:
                        current = THIRD_CAMERA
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
                status = "Fix the configuration and press R"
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
                target = task.target if current == THIRD_CAMERA and not reset_error else None
                draw_target_marker(window, data, target)
            inset.update(window, data, show_wrist and current != WRIST_CAMERA)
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
