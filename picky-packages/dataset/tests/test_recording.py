"""Exercise the recorder without a serial connection, GPU or dataset writes."""

import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np

from sim.task import PickyTask

from dataset.demonstrations import FPS, TOYS, goal_vector, instruction, saved_counts
from dataset.recording import Recording, choose_target, load_target_toy
from dataset.settings import read_config
from picky_robot.teleop import Teleop


class TestTargets(unittest.TestCase):
    def test_target_setting_defaults_and_allowed_values(self):
        with patch("dataset.recording.read_config", return_value={}):
            self.assertEqual(load_target_toy(), "random")
        for toy in ("random", *TOYS):
            with self.subTest(toy=toy), patch("dataset.recording.read_config", return_value={"target_toy": toy}):
                self.assertEqual(load_target_toy(), toy)
        for toy in (None, False, 0, "", "rabbit", ["bunny-plush"]):
            with (
                self.subTest(toy=toy),
                patch("dataset.recording.read_config", return_value={"target_toy": toy}),
                self.assertRaisesRegex(ValueError, "target_toy"),
            ):
                load_target_toy()

    def test_assignments_are_random_and_balanced(self):
        def collect(seed):
            counts = Counter()
            rng = np.random.default_rng(seed)
            sequence = []
            for _ in range(60):
                toy = choose_target(counts, rng)
                counts[toy] += 1
                sequence.append(toy)
                self.assertLessEqual(max(counts.values()) - min(counts[t] for t in TOYS), 1)
            return sequence

        sequence = collect(27)
        self.assertEqual(sequence, collect(27))
        self.assertNotEqual(sequence, collect(28))
        self.assertEqual(len(set(map(instruction, TOYS))), 12)
        self.assertEqual(Counter(sequence), Counter(dict.fromkeys(TOYS, 5)))

    def test_visible_box_and_buried_target(self):
        mask = np.full((4, 10), -1)
        mask[1:3, 4:7] = 3
        visible = goal_vector(mask, 3, 6)
        np.testing.assert_allclose(visible[:5], [0.4, 0.25, 0.7, 0.75, 1])
        hidden = goal_vector(mask, 5, 6)
        np.testing.assert_array_equal(hidden[:5], 0)
        np.testing.assert_array_equal(hidden[5:], visible[5:])
        self.assertEqual(np.flatnonzero(hidden).tolist(), [11])

    def test_local_directory_guard(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.assertRaisesRegex(ValueError, "without LeRobot metadata"):
                saved_counts(path)
            self.assertFalse(list(path.iterdir()))


class TestRecording(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = PickyTask()

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve() / "dataset"
        self.config = read_config()
        self.path = self.root.parent / "config.json"
        self.enterContext(patch("dataset.settings.CONFIG_PATH", self.path))
        self.set_target("random")
        self.control = Teleop(self.task.model, Mock())
        self.control.target = self.task.ready_pose.copy()
        counts = Counter(dict.fromkeys(TOYS[1:], 1))
        self.enterContext(patch("dataset.recording.saved_counts", return_value=counts))
        self.pile = self.enterContext(patch("dataset.recording.randomize_pile"))
        self.save = self.enterContext(patch("dataset.recording.save_success", return_value=12))
        self.recording = self.enterContext(Recording(self.task, self.root, seed=7))
        self.assertEqual(self.task.target, TOYS[0])

    def set_target(self, toy):
        self.path.write_text(json.dumps({**self.config, "target_toy": toy}), encoding="utf-8")

    def step(self):
        return self.recording.step(self.control)

    def drop_and_stop(self, toy):
        t = self.task
        joint = t.data.joint(toy + "_free")
        joint.qpos[:] = (*t.model.geom(t.bin_floor).pos[:2], 0.19, 1, 0, 0, 0)
        joint.qvel[:] = 0
        mj.mj_forward(t.model, t.data)
        for _ in range(round(2 / t.model.opt.timestep)):
            if self.step():
                return
        self.fail("Drop did not stop recording")

    def test_control_sampled_and_held_at_dataset_rate(self):
        t = self.task
        self.control.target[0] += 0.02
        before = t.data.qpos.copy()
        goal = self.control.target.copy()
        self.step()
        applied = t.data.ctrl.copy()
        self.control.target[0] -= 0.02
        for _ in range(self.recording.stride - 1):
            self.step()
        self.assertEqual(len(self.recording.frames), 1)
        self.assertAlmostEqual(t.data.time, 1 / FPS)
        np.testing.assert_allclose(t.data.ctrl, goal)
        state, action, ctrl = self.recording.frames[0]
        np.testing.assert_array_equal(state, before)
        np.testing.assert_array_equal(action, goal)
        np.testing.assert_array_equal(ctrl, applied)
        self.step()
        self.assertEqual(len(self.recording.frames), 2)
        np.testing.assert_array_equal(self.recording.frames[1][1], self.control.target)

    def test_reset_and_wrong_target_discard(self):
        seed = self.recording.seed
        self.step()
        self.recording.reset()
        self.assertNotEqual(self.recording.seed, seed)
        self.assertEqual(self.pile.call_count, 2)
        self.assertFalse(self.recording.frames)
        self.drop_and_stop(TOYS[1])
        self.assertTrue(self.task.failure)
        self.assertFalse(self.recording.frames)
        self.assertEqual(self.recording.counts.total(), 11)
        self.save.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_fixed_target_across_resets_and_switch_back_to_random(self):
        self.set_target("panda-plush")
        self.recording.reset()
        self.assertEqual(self.task.target, "panda-plush")
        self.assertIn("fixed", self.recording.label("align"))
        seed = self.recording.seed
        self.drop_and_stop("bunny-plush")
        self.assertTrue(self.task.failure)
        self.save.assert_not_called()

        self.recording.reset()
        self.assertNotEqual(self.recording.seed, seed)
        self.assertEqual(self.pile.call_count, 3)
        self.assertEqual(self.task.target, "panda-plush")
        self.step()
        self.set_target("random")
        self.drop_and_stop("panda-plush")
        self.recording.pending[0][1].result(timeout=2)
        self.assertEqual(self.save.call_args.args[2], "panda-plush")
        self.recording.poll()
        self.recording.reset()
        self.assertEqual(self.task.target, "bunny-plush")
        self.assertIn("random", self.recording.label("align"))

    def test_bad_target_rejected_before_discarding_current_attempt(self):
        self.step()
        self.set_target("unknown")
        with self.assertRaisesRegex(ValueError, "target_toy"):
            self.recording.reset()
        self.assertEqual(len(self.recording.frames), 1)
        self.assertEqual(self.task.target, "bunny-plush")
        self.assertEqual(self.pile.call_count, 1)

    def test_success_commits_once_after_writer_finishes(self):
        self.drop_and_stop(TOYS[0])
        self.assertTrue(self.step())
        self.assertEqual(self.recording.counts[TOYS[0]], 0)
        self.recording.pending[0][1].result(timeout=2)
        self.save.assert_called_once()
        root, _, target, seed, frames, _, repo_id = self.save.call_args.args
        self.assertEqual(repo_id, self.recording.repo_id)
        self.assertEqual((root, target, seed), (self.root, TOYS[0], self.recording.seed))
        self.assertGreater(len(frames), 1)
        self.recording.poll()
        self.recording.poll()
        self.assertEqual(self.recording.counts[TOYS[0]], 1)
        self.assertIn("Saved episode 12", self.recording.label("paused"))

    def test_reset_while_saving_keeps_both_episodes_separate(self):
        release = Event()
        self.save.side_effect = lambda *args: release.wait(timeout=5) and 1
        self.recording.counts.clear()
        self.drop_and_stop(TOYS[0])
        try:
            self.recording.reset()
            self.assertNotEqual(self.task.target, TOYS[0])
            self.step()
            self.assertIn("Saving", self.recording.label("running"))
        finally:
            release.set()
        self.recording.pending[0][1].result(timeout=2)
        self.recording.poll()
        self.assertGreater(len(self.save.call_args.args[4]), 1)
        self.assertEqual(len(self.recording.frames), 1)
        self.assertEqual(self.recording.counts, Counter({TOYS[0]: 1}))

    def test_save_error_does_not_increment_counts(self):
        self.save.side_effect = OSError("Disk full")
        self.drop_and_stop(TOYS[0])
        with self.assertRaisesRegex(OSError, "Disk full"):
            self.recording.pending[0][1].result(timeout=2)
        with self.assertRaisesRegex(OSError, "Disk full"):
            self.recording.poll()
        self.assertEqual(self.recording.counts[TOYS[0]], 0)
