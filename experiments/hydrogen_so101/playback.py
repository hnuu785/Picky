"""Display live physics steps and export the same trajectory as a video."""

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import cv2
import mujoco
import numpy as np
from PIL import Image

# Sample at a fixed simulated time interval for both physics timesteps.
FPS = 25
SPEED = 1.5


@dataclass
class Frame:
    stage: str
    time: float
    qpos: np.ndarray
    title: str
    selection: Image.Image | None


class Playback:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, title: str):
        self.model = model
        self.data = data
        self.title = title
        self.viewer = None
        self.selection = None
        self.dual_view = False
        self.frames: list[Frame] = []
        self.replay = Event()
        self.start = 0.
        self.stride = round(SPEED / FPS / model.opt.timestep)

    def open(self, selected: Image.Image | None = None) -> None:
        from mujoco import viewer

        self.viewer = viewer.launch_passive(
            self.model, self.data, show_left_ui=False, show_right_ui=False,
            key_callback=lambda key: self.replay.set() if key == ord("R") else None,
        )
        with self.viewer.lock():
            self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            self.viewer.cam.fixedcamid = self.model.camera("demo").id
        if selected is not None:
            self.show_selection(selected)
        else:
            self.display("Ready")

    def show_selection(self, selected: Image.Image) -> None:
        """Refresh the chosen point on each re-observation, excluding API wait time."""
        self.set_inset(selected)
        self.display("Ready")
        time.sleep(1.2)
        self.start = time.monotonic() - self.data.time / SPEED

    def set_inset(self, selected: Image.Image) -> None:
        self.selection = selected
        rect = mujoco.MjrRect(16, 16, 240, 180)
        self.viewer.set_images((rect, np.asarray(selected.resize((240, 180)))))

    def display(self, stage: str) -> None:
        if not self.viewer.is_running():
            raise InterruptedError("Viewer closed.")
        self.viewer.set_texts((mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                               self.title, stage))
        self.viewer.sync()

    def step(self, stage: str) -> None:
        """Called after each physics step. Display and recording never drive the joints."""
        new_stage = not self.frames or stage != self.frames[-1].stage
        if new_stage:
            print(f"{self.data.time:5.2f} s   {stage}", flush=True)
        elif round(self.data.time / self.model.opt.timestep) % self.stride:
            return
        self.frames.append(Frame(stage, self.data.time, self.data.qpos.copy(), self.title, self.selection))
        if self.viewer is not None:
            if len(self.frames) == 1:
                self.start = time.monotonic()
            self.display(stage)
            time.sleep(max(0., self.start + self.data.time / SPEED - time.monotonic()))

    def wait(self, status: str) -> None:
        """Keep the window open. R replays recorded states without a new API call."""
        if self.viewer is None or not self.viewer.is_running():
            return
        label = status + ("   [R] Replay" if self.frames else "")
        self.display(label)
        while self.viewer.is_running():
            if not self.replay.wait(timeout=.1):
                self.viewer.sync()
                continue
            self.replay.clear()
            for frame in self.frames:
                self.title = frame.title
                if frame.selection is not None and frame.selection is not self.selection:
                    self.set_inset(frame.selection)
                self.data.qpos[:] = frame.qpos
                self.data.time = frame.time
                mujoco.mj_forward(self.model, self.data)
                self.display("Replay / " + frame.stage)
                time.sleep(1 / FPS)
            self.display(label)

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()

    def save_video(self, output: Path) -> None:
        """Render offline from saved states to keep encoding out of the control loop."""
        width, height = 960, 720
        video_width = width + 480 if self.dual_view else width
        command = [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{video_width}x{height}", "-r", str(FPS), "-i", "-", "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(output),
        ]
        state = mujoco.MjData(self.model)
        with mujoco.Renderer(self.model, height, width) as camera, subprocess.Popen(
            command, stdin=subprocess.PIPE
        ) as encoder:
            for frame in self.frames:
                state.qpos[:] = frame.qpos
                state.time = frame.time
                mujoco.mj_forward(self.model, state)
                camera.update_scene(state, camera="demo")
                side = camera.render()
                if self.dual_view:
                    # The second view uses the exact same joint and object states.
                    camera.update_scene(state, camera="overhead")
                    side = np.hstack((side, camera.render()[:, 240:720]))
                    # Label each action so an exported comparison cannot be
                    # mistaken for a model decision outside the live viewer.
                    cv2.rectangle(side, (0, 0), (video_width - 1, 47), (20, 35, 49), -1)
                    for text, x, color in ((frame.title, 20, (240, 246, 252)),
                                           (frame.stage, width + 18, (104, 241, 201))):
                        cv2.putText(side, text, (x, 32), cv2.FONT_HERSHEY_SIMPLEX,
                                    .73, color, 2, cv2.LINE_AA)
                encoder.stdin.write(side.tobytes())
        if encoder.returncode:
            raise RuntimeError("ffmpeg could not write the recording.")
