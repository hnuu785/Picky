"""Preview the MuJoCo workcell or drive it with an SO-101 Leader."""

import argparse
import sys
from pathlib import Path

from picky_robot.settings import load_ready_pose
from picky_robot.teleop import Teleop, load_leader_config, open_leader, usb_ports
from sim.camera import THIRD_CAMERA, VIEWS
from sim.task import PickyTask
from sim.viewer import render, show, use_mjpython

OUTPUT = Path(__file__).resolve().parent / "outputs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--render", action="store_true", help="Save all views to outputs/ and exit")
    mode.add_argument("--teleop", action="store_true", help="Follow the real SO-101 Leader")
    mode.add_argument("--list-ports", action="store_true", help="List USB serial ports without opening them")
    parser.add_argument("--port", help="Override the Leader serial port in robot-config.json")
    parser.add_argument("--leader-id", help="Override the LeRobot calibration ID in robot-config.json")
    parser.add_argument("--camera", choices=(*VIEWS, "free"))
    args = parser.parse_args()
    if (args.port is not None or args.leader_id is not None) and not args.teleop:
        parser.error("--port and --leader-id require --teleop")
    if args.list_ports:
        print("\n".join(usb_ports()) or "No USB serial ports found.")
        return
    if not args.render:
        use_mjpython(*sys.argv)
    try:
        task = PickyTask(ready_pose_loader=load_ready_pose)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.render:
        render(task, OUTPUT)
    elif args.teleop:
        try:
            port, leader_id = load_leader_config(args.port, args.leader_id)
            with open_leader(port, leader_id) as leader:
                control = Teleop(task.model, leader)
                print("Match the on-screen goals, then press P to follow.", flush=True)
                try:
                    show(task, args.camera or THIRD_CAMERA, control)
                except KeyboardInterrupt:
                    print("Closing the session.", flush=True)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            parser.exit(1, f"SO-101 teleoperation stopped: {exc}\n")
    else:
        show(task, args.camera or "overview")


if __name__ == "__main__":
    main()
