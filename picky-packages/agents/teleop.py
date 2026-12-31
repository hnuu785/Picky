"""Read a calibrated SO-101 Leader with LeRobot and drive only MuJoCo."""

from contextlib import contextmanager

import numpy as np

from sim.robot import ARM, JOINTS

from .settings import read_robot_config

ALIGN_TOLERANCE_DEG = 5


def load_leader_config(port=None, leader_id=None):
    """Use command-line overrides for this run only."""
    config = read_robot_config()
    if "port" not in config:
        raise ValueError("robot-config.json must contain an object with port and leader_id")
    if port is None:
        port = config["port"]
    if leader_id is None:
        leader_id = config.get("leader_id")
    if port is not None and (not isinstance(port, str) or not port.strip()):
        raise ValueError("robot-config.json: port must be a serial device name or null for auto-detection")
    if not isinstance(leader_id, str) or not leader_id.strip():
        raise ValueError("robot-config.json: leader_id must be a non-empty LeRobot calibration ID")
    return port.strip() if port is not None else None, leader_id.strip()


def usb_ports():
    from serial.tools.list_ports import comports

    return sorted(
        p.device
        for p in comports()
        if p.vid is not None or p.device.startswith(("/dev/cu.usb", "/dev/ttyUSB", "/dev/ttyACM"))
    )


def resolve_port(port):
    if port:
        return port
    ports = usb_ports()
    if not ports:
        raise ConnectionError("No USB serial port found. Connect the SO-101 Leader and check its power.")
    if len(ports) != 1:
        raise ConnectionError(
            f"Multiple USB ports: {', '.join(ports)}. Set port in robot-config.json or use --port."
        )
    return ports[0]


@contextmanager
def open_leader(port, leader_id):
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    port = resolve_port(port)
    leader = SO101Leader(SO101LeaderConfig(port=port, id=leader_id, use_degrees=True))
    if set(leader.calibration) != set(JOINTS):
        raise ValueError(f"Missing or incomplete SO-101 calibration: {leader.calibration_fpath}")
    print(f"Connecting SO-101 Leader {leader_id} on {port}...", flush=True)
    # SOLeader.connect() can run calibration and rewrite motor settings. Check
    # the bus first and use only existing calibration for this input device.
    try:
        leader.bus.connect()
        if not leader.is_calibrated:
            raise ValueError(f"Motor calibration does not match {leader_id}. Check --port and --leader-id.")
        leader.disable_torque()
        yield leader
    finally:
        # Never write to an unverified device, even on an early exit.
        leader.bus.disconnect(disable_torque=False)


class Teleop:
    """Map the leader by joint name and slew position targets at the physics rate."""

    def __init__(self, model, leader):
        self.leader = leader
        self.indices = np.array([model.actuator(name).id for name in JOINTS])
        self.low, self.high = model.actuator_ctrlrange[self.indices].T
        self.max_step = model.opt.timestep * np.array([3.5] * len(ARM) + [6.0])
        self.measured = None
        self.target = None

    def read(self):
        action = self.leader.get_action()
        values = np.array([action[f"{name}.pos"] for name in JOINTS], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite SO-101 reading")
        values[:-1] = np.deg2rad(values[:-1])
        values[-1] = self.low[-1] + (self.high[-1] - self.low[-1]) * values[-1] / 100
        self.measured = values
        self.target = np.clip(values, self.low, self.high)

    def alignment_text(self, ready_pose):
        """Show the signed adjustment on the Leader, before MuJoCo limit clipping."""
        current = np.rad2deg(self.measured)
        goal = np.rad2deg(ready_pose)
        move = goal - current
        rows = ["  Now      Goal      Move"]
        for actual, target, delta in zip(current, goal, move, strict=True):
            mark = "OK" if abs(delta) <= ALIGN_TOLERANCE_DEG + 1e-9 else ""
            rows.append(f"{actual:z6.1f}   {target:z6.1f}   {delta:+z6.1f}  {mark}")
        return "\n".join(("Joint (deg)", *JOINTS)), "\n".join(rows)

    def apply(self, data, target=None):
        # Leave qpos to the contact solver, including when closing on a toy.
        current = data.ctrl[self.indices]
        goal = self.target if target is None else target
        data.ctrl[self.indices] = current + np.clip(goal - current, -self.max_step, self.max_step)
