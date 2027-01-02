"""SO-101 pick and place, with an optional target-only delivery check."""

from collections.abc import Callable
from pathlib import Path

import mujoco as mj
import numpy as np

from .robot import JOINTS, set_ready_pose

SCENE = Path(__file__).with_name("scene.xml")
HOLD_SECONDS = 0.30

# The order defines the target IDs stored in the dataset and used by policies.
TOYS = (
    "bunny-plush",
    "dinosaur-plush",
    "elephant-plush",
    "fox-plush",
    "giant-teddy-bear",
    "octopus-plush",
    "panda-plush",
    "patchwork-teddy-bear",
    "penguin-plush",
    "sleepy-cat-plush",
    "unicorn-plush",
    "whale-plush",
)


def instruction(name):
    toy = name.removesuffix("-plush").replace("-", " ")
    return f"Pick up the {toy} and put it in the collection bin."


class PickyTask:
    def __init__(self, ready_pose_loader: Callable[[mj.MjModel], np.ndarray] | None = None):
        """Use the scene keyframe unless the caller supplies a ready pose loader."""
        self.model = mj.MjModel.from_xml_path(str(SCENE))
        self.data = mj.MjData(self.model)
        self.ready_pose_loader = ready_pose_loader
        self.toys = {
            int(self.model.jnt_bodyid[j]): self.model.body(int(self.model.jnt_bodyid[j])).name
            for j, kind in enumerate(self.model.jnt_type)
            if kind == mj.mjtJoint.mjJNT_FREE
        }
        self.toy_ids = np.array(list(self.toys))
        self.bin_floor = self.model.geom("bin_floor").id
        wall = self.model.geom("bin_near")
        self.bin_top = wall.pos[2] + wall.size[2]
        self.robot = self.model.body("base").id
        self.reset()

    def reset(self):
        # Read any caller settings before discarding the current episode.
        angles = self.ready_pose_loader(self.model) if self.ready_pose_loader is not None else None
        mj.mj_resetDataKeyframe(self.model, self.data, self.model.key("ready").id)
        if angles is None:
            self.ready_pose = np.array([self.data.joint(name).qpos[0] for name in JOINTS])
        else:
            self.ready_pose = angles
            set_ready_pose(self.data, angles)
        mj.mj_forward(self.model, self.data)
        self.since = {}
        self.target = None
        self.failure = None
        self.delivered = None

    def _check_target(self, candidates, contacts, held):
        """Reject a wrong drop immediately, even if the toy never settles."""
        floor = self.model.geom(self.bin_floor)
        centers = self.data.xipos[self.toy_ids]
        above = np.all(abs(centers[:, :2] - floor.pos[:2]) < floor.size[:2], axis=1)
        over_bin = set(self.toy_ids[above])
        inside = set(self.toy_ids[above & (centers[:, 2] < self.bin_top)])

        # A second toy can rest on the first above the rim without touching the floor.
        if inside and len(over_bin) > len(inside):
            for a, b in contacts:
                if a in over_bin and b in over_bin and (a in inside or b in inside):
                    inside.update((a, b))

        for body in sorted(inside - held):
            if self.toys[body] != self.target:
                self.failure = "Multiple toys in bin" if len(inside) > 1 else f"Wrong toy: {self.toys[body]}"
                return set()
        # Wait for any other toy still above the opening to clear or land.
        return candidates & inside if len(over_bin) == 1 else set()

    def step(self):
        """Return the successful toy name, or None. A failure persists until reset."""
        mj.mj_step(self.model, self.data)
        if self.delivered or self.failure:
            return self.delivered
        m, d = self.model, self.data
        # A stationary toy above the bin or still in the hand does not count.
        pairs = d.contact.geom
        touching_floor = pairs[pairs[:, 0] == self.bin_floor, 1]
        touching_floor = np.append(touching_floor, pairs[pairs[:, 1] == self.bin_floor, 0])
        candidates = set(m.geom_bodyid[touching_floor]).intersection(self.toys)
        if candidates or self.target is not None:
            bodies = m.geom_bodyid[pairs]
            held = set(bodies[m.body_rootid[bodies[:, 0]] == self.robot, 1])
            held.update(bodies[m.body_rootid[bodies[:, 1]] == self.robot, 0])
            if self.target is not None:
                candidates = self._check_target(candidates, bodies, held)
            candidates.difference_update(held)
        for body in self.since.keys() - candidates:
            del self.since[body]
        for body in sorted(candidates):
            angular, linear = d.cvel[body].reshape(2, 3)
            if np.linalg.norm(linear) > 0.025 or np.linalg.norm(angular) > 1.0:
                self.since.pop(body, None)
                continue
            start = self.since.setdefault(body, d.time)
            if d.time - start >= HOLD_SECONDS:
                self.delivered = self.toys[body]
                break
        return self.delivered
