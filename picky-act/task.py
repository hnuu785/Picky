"""SO-101 pick and place. A settled toy in the collection bin ends the task."""

from pathlib import Path

import mujoco as mj
import numpy as np

SCENE = Path(__file__).with_name("scene.xml")
HOLD_SECONDS = 0.30


class PickyTask:
    def __init__(self):
        self.model = mj.MjModel.from_xml_path(str(SCENE))
        self.data = mj.MjData(self.model)
        self.toys = {
            int(self.model.jnt_bodyid[j]): self.model.body(int(self.model.jnt_bodyid[j])).name
            for j, kind in enumerate(self.model.jnt_type)
            if kind == mj.mjtJoint.mjJNT_FREE
        }
        self.bin_floor = self.model.geom("bin_floor").id
        self.robot = self.model.body("base").id
        self.reset()

    def reset(self):
        mj.mj_resetDataKeyframe(self.model, self.data, self.model.key("ready").id)
        mj.mj_forward(self.model, self.data)
        self.since = {}
        self.delivered = None

    def step(self):
        """Advance by one physics tick. Return the first delivered toy name, or None."""
        mj.mj_step(self.model, self.data)
        if self.delivered:
            return self.delivered
        m, d = self.model, self.data
        # A stationary toy above the bin or still in the hand does not count.
        pairs = d.contact.geom
        touching_floor = pairs[pairs[:, 0] == self.bin_floor, 1]
        touching_floor = np.append(touching_floor, pairs[pairs[:, 1] == self.bin_floor, 0])
        candidates = set(m.geom_bodyid[touching_floor]).intersection(self.toys)
        if candidates:
            bodies = m.geom_bodyid[pairs]
            held = bodies[m.body_rootid[bodies[:, 0]] == self.robot, 1]
            candidates.difference_update(held)
            candidates.difference_update(bodies[m.body_rootid[bodies[:, 1]] == self.robot, 0])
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
