"""Track absolute gripper poses with the simulated five-axis SO-101 arm."""

import mujoco as mj
import numpy as np
from sim.robot import ARM, JointPositionControl

EEF_SITE = "gripperframe"
# One radian of orientation error is weighted like this much position error.
ORIENTATION_WEIGHT = 0.045


def quaternion(rotation: np.ndarray) -> np.ndarray:
    result = np.empty(4)
    mj.mju_mat2Quat(result, rotation)
    return result


class EndEffectorControl:
    def __init__(self, model: mj.MjModel, joints: JointPositionControl):
        self.model = model
        self.joints = joints
        self.scratch = mj.MjData(model)
        self.site = model.site(EEF_SITE).id
        self.positions = [model.joint(name).qposadr[0] for name in ARM]
        self.dofs = [model.joint(name).dofadr[0] for name in ARM]
        arm_limits = np.array([model.joint(name).range for name in ARM]).T
        self.low = np.maximum(joints.low[:-1], arm_limits[0])
        self.high = np.minimum(joints.high[:-1], arm_limits[1])
        self.jac_position = np.zeros((3, model.nv))
        self.jac_rotation = np.zeros((3, model.nv))
        self.damping = 0.012**2 * np.eye(len(ARM))

    def target_joints(self, data: mj.MjData, action: np.ndarray) -> np.ndarray:
        scratch = self.scratch
        scratch.qpos[:] = data.qpos
        position = action[:3].copy()
        position[2] = max(0.012, position[2])
        desired_rotation = action[3:7]
        angles = np.clip(data.qpos[self.positions], self.low, self.high)
        best_angles, best_error = angles, np.inf
        rotation_error = np.empty(3)
        # Five axes cannot realize arbitrary 6D poses. Prioritize position and
        # retain the closest feasible orientation found from the current pose.
        for _ in range(24):
            scratch.qpos[self.positions] = angles
            mj.mj_kinematics(self.model, scratch)
            site = scratch.site(self.site)
            mj.mju_subQuat(rotation_error, desired_rotation, quaternion(site.xmat))
            world_rotation_error = site.xmat.reshape(3, 3) @ rotation_error
            error = np.r_[position - site.xpos, ORIENTATION_WEIGHT * world_rotation_error]
            norm = np.linalg.norm(error)
            if norm < best_error:
                best_angles, best_error = angles, norm
            if norm < 0.001:
                break

            mj.mj_comPos(self.model, scratch)
            mj.mj_jacSite(self.model, scratch, self.jac_position, self.jac_rotation, self.site)
            jacobian = np.vstack((
                self.jac_position[:, self.dofs],
                ORIENTATION_WEIGHT * self.jac_rotation[:, self.dofs],
            ))
            step = np.linalg.solve(jacobian.T @ jacobian + self.damping, jacobian.T @ error)
            updated = np.clip(angles + np.clip(step, -0.18, 0.18), self.low, self.high)
            if np.max(abs(updated - angles)) < 0.0001:
                break
            angles = updated

        closure = action[-1]
        gripper = (1 - closure) * self.joints.high[-1] + closure * self.joints.low[-1]
        return np.r_[best_angles, gripper]
