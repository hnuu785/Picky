"""SO-101 joints and ready pose used by the simulated workcell."""

import math

import numpy as np

ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
JOINTS = (*ARM, "gripper")

DEFAULT_READY_POSE_DEG = dict(zip(JOINTS, (-5, -80, 20, 85, -90, 23), strict=True))


def ready_pose_from_degrees(model, pose, field="ready_pose_deg"):
    """Convert all six named angles from degrees to feasible MuJoCo setpoints."""
    if not isinstance(pose, dict) or set(pose) != set(JOINTS):
        raise ValueError(f"{field} must contain exactly {', '.join(JOINTS)}")

    angles = []
    for name in JOINTS:
        value = pose[name]
        joint_field = f"{field}.{name}"
        if type(value) not in (float, int) or not -math.inf < value < math.inf:
            raise ValueError(f"{joint_field} must be a finite number in degrees")
        joint = model.joint(name).range
        ctrl = model.actuator(name).ctrlrange
        low, high = max(joint[0], ctrl[0]), min(joint[1], ctrl[1])
        low_deg, high_deg = math.degrees(low), math.degrees(high)
        # MJCF rounds some limits, e.g. 95 degrees is stored as 1.65806 rad.
        if not low_deg - 0.0005 <= value <= high_deg + 0.0005:
            raise ValueError(f"{joint_field} must be within {low_deg:.2f} to {high_deg:.2f} degrees")
        angles.append(np.clip(math.radians(value), low, high))
    return np.array(angles)


def set_ready_pose(data, angles):
    """Set both state and servo goals without touching the free joints of toys."""
    for name, angle in zip(JOINTS, angles, strict=True):
        data.joint(name).qpos[0] = angle
        data.actuator(name).ctrl[0] = angle
