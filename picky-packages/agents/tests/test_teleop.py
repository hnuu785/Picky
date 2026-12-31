"""Run without a USB device. Motor reads are synthetic, MuJoCo runs normally."""

import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from sim.task import PickyTask

from sim.viewer import show
from picky_robot.teleop import JOINTS, Teleop, load_leader_config, open_leader, resolve_port


def action(*values):
    return dict(zip((name + ".pos" for name in JOINTS), values, strict=True))


class TestLeaderConfig(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "robot-config.json"
        self.enterContext(patch("picky_robot.settings.ROBOT_CONFIG_PATH", self.path))

    def test_config_and_independent_overrides(self):
        self.path.write_text('{"port": "/dev/cu.usbmodem123", "leader_id": "test_arm"}')
        self.assertEqual(load_leader_config(), ("/dev/cu.usbmodem123", "test_arm"))
        self.assertEqual(load_leader_config(port="COM3"), ("COM3", "test_arm"))
        self.assertEqual(load_leader_config(leader_id="other"), ("/dev/cu.usbmodem123", "other"))

    def test_auto_port(self):
        self.path.write_text('{"port": null, "leader_id": "test_arm"}')
        self.assertEqual(load_leader_config(), (None, "test_arm"))

    def test_invalid_config(self):
        for contents in (
            "{",
            "[]",
            "{}",
            '{"port": null}',
            '{"port": null, "leader_id": " "}',
            '{"port": 3, "leader_id": "test"}',
        ):
            with self.subTest(contents=contents), self.assertRaisesRegex(ValueError, "config.json"):
                self.path.write_text(contents)
                load_leader_config()


class TestTeleop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = PickyTask()

    def setUp(self):
        self.task.reset()
        self.leader = Mock()
        self.control = Teleop(self.task.model, self.leader)

    def test_units_names_and_limits(self):
        positions = action(-45, 30, 90, -15, 180, 25)
        self.leader.get_action.return_value = dict(reversed(positions.items()))
        self.control.read()
        low, high = self.task.model.actuator_ctrlrange.T
        expected = [*np.deg2rad([-45, 30, 90, -15]), high[4], low[5] + 0.25 * (high[5] - low[5])]
        np.testing.assert_allclose(self.control.target, expected)
        for raw, expected in [(-300, low), (300, high)]:
            self.leader.get_action.return_value = action(*([raw] * 6))
            self.control.read()
            np.testing.assert_allclose(self.control.target, expected)

    def test_tracking_uses_actuators(self):
        t = self.task
        qpos = t.data.qpos.copy()
        ctrl = t.data.ctrl.copy()
        self.leader.get_action.return_value = action(12, -80, 25, 77, -78, 42)
        self.control.read()
        self.control.apply(t.data)
        np.testing.assert_array_equal(t.data.qpos, qpos)
        self.assertTrue(np.all(np.abs(t.data.ctrl - ctrl) <= self.control.max_step + 1e-12))
        for _ in range(300):
            self.control.apply(t.data)
            t.step()
        np.testing.assert_allclose(t.data.ctrl, self.control.target)
        np.testing.assert_allclose(t.data.qpos[:6], self.control.target, atol=0.01)
        self.assertFalse(t.data.warning.number.any())

    def test_alignment_shows_signed_moves_and_gripper_degrees(self):
        ready = np.deg2rad([-5, -80, 20, 85, -90, 23])
        self.leader.get_action.return_value = action(10, -105, 20, 85, -90, 30)
        self.control.read()
        names, values = self.control.alignment_text(ready)
        self.assertEqual(names.splitlines()[1:], list(JOINTS))
        rows = values.splitlines()[1:]
        self.assertEqual(rows[0].split(), ["10.0", "-5.0", "-15.0"])
        self.assertEqual(rows[1].split(), ["-105.0", "-80.0", "+25.0"])
        self.assertEqual(rows[-1].split(), ["23.0", "23.0", "+0.0", "OK"])

    def test_wait_for_p_and_realign_after_reset(self):
        self.leader.get_action.return_value = action(12, -80, 25, 77, -78, 42)
        window = Mock(cam=SimpleNamespace())
        window.lock.side_effect = nullcontext
        window.is_running.side_effect = [True] * 6 + [False]
        history = []

        def sync():
            data = self.task.data
            history.append((data.time, data.qpos.copy(), data.ctrl.copy(), self.leader.get_action.call_count))
            key = {2: "P", 4: "R"}.get(len(history))
            if key:
                launch.call_args.kwargs["key_callback"](ord(key))

        window.sync.side_effect = sync
        with (
            patch("mujoco.viewer.launch_passive", return_value=nullcontext(window)) as launch,
            patch("sim.viewer.time", monotonic=Mock(side_effect=iter(np.arange(100) * 0.01))),
        ):
            show(self.task, "overview", self.control)
        self.assertGreater(history[3][0], 0)
        self.assertEqual([item[3] for item in history], [1, 2, 3, 4, 5, 6])
        for i in (0, 1, 4, 5):
            elapsed, qpos, ctrl, _ = history[i]
            self.assertEqual(elapsed, 0)
            np.testing.assert_allclose(qpos[:6], self.task.ready_pose)
            np.testing.assert_allclose(ctrl, self.task.ready_pose)

    def test_bad_input(self):
        self.leader.get_action.return_value = action(1, 2, float("nan"), 4, 5, 6)
        with self.assertRaises(ValueError):
            self.control.read()
        self.leader.get_action.return_value = {}
        with self.assertRaises(KeyError):
            self.control.read()

    @patch("picky_robot.teleop.usb_ports")
    def test_port_selection(self, ports):
        for devices in ([], ["A", "B"]):
            ports.return_value = devices
            with self.assertRaises(ConnectionError):
                resolve_port(None)
        ports.return_value = ["C"]
        self.assertEqual(resolve_port(None), "C")
        self.assertEqual(resolve_port("D"), "D")

    @patch("lerobot.teleoperators.so_leader.SO101Leader")
    def test_wrong_calibration_does_not_write(self, make):
        leader = make.return_value
        leader.calibration = dict.fromkeys(JOINTS)
        leader.is_calibrated = False
        with self.assertRaisesRegex(ValueError, "does not match"), open_leader("mock", "test"):
            self.fail("Unexpected connection")
        leader.disable_torque.assert_not_called()
        leader.bus.disconnect.assert_called_once_with(disable_torque=False)

    @patch("lerobot.teleoperators.so_leader.SO101Leader")
    def test_disconnect_on_read_failure(self, make):
        leader = make.return_value
        leader.calibration = dict.fromkeys(JOINTS)
        leader.is_calibrated = True
        leader.get_action.side_effect = ConnectionError("USB disconnected")
        with (
            self.assertRaisesRegex(ConnectionError, "USB disconnected"),
            open_leader("mock", "test") as device,
        ):
            Teleop(self.task.model, device).read()
        leader.disable_torque.assert_called_once()
        leader.bus.disconnect.assert_called_once_with(disable_torque=False)
        leader.send_feedback.assert_not_called()
        leader.calibrate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
