"""Fixed or balanced random targets, synchronized control and success-only recording."""

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from copy import copy

import mujoco as mj
import numpy as np

from demonstrations import (
    DEFAULT_ROOT,
    FPS,
    REPO_ID,
    TOYS,
    instruction,
    save_success,
    saved_counts,
)
from pile import randomize_pile
from settings import read_config


def load_target_toy():
    target = read_config().get("target_toy", "random")
    if target != "random" and target not in TOYS:
        raise ValueError(f"config.json: target_toy must be random or one of {', '.join(TOYS)}")
    return target


def choose_target(counts, rng):
    fewest = min(counts[toy] for toy in TOYS)
    return str(rng.choice([toy for toy in TOYS if counts[toy] == fewest]))


class Recording:
    def __init__(self, task, root=DEFAULT_ROOT, seed=None, repo_id=REPO_ID):
        self.task = task
        self.root = root.expanduser().resolve()
        self.repo_id = repo_id
        self.rng = np.random.default_rng(seed)
        if set(task.toys.values()) != set(TOYS):
            raise ValueError("The scene does not match the dataset's 12 target IDs.")
        stride = 1 / (FPS * task.model.opt.timestep)
        self.stride = round(stride)
        if not np.isclose(stride, self.stride):
            raise ValueError("The physics rate must be an integer multiple of the recording FPS.")
        self.counts = saved_counts(self.root)
        self.pending = deque()
        self.frames = []
        self.reset()

    def __enter__(self):
        # The live session can start another scene while the writer replays the previous one.
        self.render_model = copy(self.task.model)
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dataset")
        return self

    def __exit__(self, *_):
        # Closing the viewer discards unfinished attempts, but finishes a successful save.
        self.writer.shutdown(wait=True)
        self.poll()
        self.frames.clear()

    def reset(self):
        target = load_target_toy()
        self.task.reset()
        self.frames.clear()
        self.ticks = 0
        self.seed = int(self.rng.integers(0, 2**31))
        randomize_pile(self.task, np.random.default_rng(self.seed))
        self.target_mode = "random" if target == "random" else "fixed"
        if target == "random":
            reserved = Counter(toy for toy, _ in self.pending)
            target = choose_target(self.counts + reserved, self.rng)
        self.task.target = target
        print(f"Scene {self.seed}   Target ({self.target_mode})   {instruction(target)}", flush=True)

    def step(self, control):
        """Advance one physics tick. Hold each recorded command for exactly one frame."""
        task = self.task
        if task.failure or task.delivered:
            return True
        sample = self.ticks % self.stride == 0
        if sample:
            self.goal = control.target.copy()
        control.apply(task.data, self.goal)
        if sample:
            self.frames.append((task.data.qpos.copy(), self.goal, task.data.ctrl[control.indices].copy()))
        self.ticks += 1
        delivered = task.step()
        if task.failure:
            self.frames.clear()
            print(f"Discarded. {task.failure}. Press R for a new scene.", flush=True)
            return True
        if delivered is None:
            return False
        if delivered != task.target:
            raise RuntimeError("Delivery does not match the recording target.")
        # Transfer ownership so R cannot clear a successful episode, even during encoding.
        frames, self.frames = self.frames, []
        if not self.pending:
            self.progress = 0
        job = self.writer.submit(self._save, delivered, self.seed, frames)
        self.pending.append((delivered, job))
        return True

    def _save(self, target, seed, frames):
        def progress(n):
            self.progress = 100 * n // len(frames)

        progress(0)
        return save_success(self.root, self.render_model, target, seed, frames, progress, self.repo_id)

    def poll(self):
        while self.pending and self.pending[0][1].done():
            target, job = self.pending.popleft()
            number = job.result()
            self.counts[target] += 1
            print(f"Saved episode {number} ({target}) in {self.root}", flush=True)

    def label(self, mode):
        target = self.task.target
        line = (
            f"Target ({self.target_mode})   {target.replace('-', ' ')}     /     {self.counts[target]} saved"
            f"     /     {self.counts.total()} total"
        )
        if self.pending:
            line += (
                f"\nSaving   {self.pending[0][0]}   {self.progress}%     /     {len(self.pending)} pending"
            )
        if self.task.failure:
            return f"{line}\nNot saved   {self.task.failure}     /     R  next"
        if self.task.delivered:
            if self.pending:
                return f"{line}\nTarget delivered     /     R  next"
            return f"{line}\nSaved episode {self.counts.total()}     /     R  next"
        if mode == "align":
            return f"{line}\nMatch Leader to Goal, then press P to record"
        phase = "REC" if mode == "running" else "Paused"
        return f"{line}\n{phase}   {len(self.frames) // FPS}s     /     P  pause or resume     R  discard"

    def mark_target(self, window, visible):
        """Draw brackets only in the live Third-Cam, even for a fully buried toy."""
        with window.lock():
            scene = window.user_scn
            scene.ngeom = 0
            if not visible:
                return
            data = self.task.data
            cam = data.cam("Third-Cam")
            # Bring the marker forward along the camera ray to avoid occlusion.
            center = cam.xpos + 0.4 * (data.body(self.task.target).xipos - cam.xpos)
            right, up = cam.xmat.reshape(3, 3).T[:2] * 0.016
            line = mj.mjtGeom.mjGEOM_LINE
            for x in (right, -right):
                for y in (up, -up):
                    corner = center + x + y
                    for direction in (x, y):
                        geom = scene.geoms[scene.ngeom]
                        mj.mjv_initGeom(
                            geom,
                            line,
                            np.zeros(3),
                            corner,
                            np.eye(3).ravel(),
                            np.array([0.1, 1, 0.55, 1], dtype=np.float32),
                        )
                        mj.mjv_connector(geom, line, 4, corner, corner - 0.55 * direction)
                        geom.emission = 1
                        scene.ngeom += 1
