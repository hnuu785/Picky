"""Exercise recording and sync offline, with real LeRobot files and an in-memory Hub."""

import json
import shutil
import unittest
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import numpy as np
from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError
from huggingface_hub.hf_api import BlobLfsInfo, RepoSibling
from huggingface_hub.utils.sha import git_hash

from sim.task import PickyTask

from dataset import demonstrations as demos
from dataset import main
from dataset.dataset_files import MUTABLE, dataset_files
from dataset.dataset_hub import DatasetHub
from dataset.settings import DatasetConfig, load_dataset_config


class TestDatasetConfig(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "config.json"
        self.enterContext(patch("dataset.settings.CONFIG_PATH", self.path))
        robot_path = self.path.with_name("robot-config.json")
        robot_path.write_text('{"port": null, "leader_id": "test"}')
        self.enterContext(patch("picky_robot.settings.ROBOT_CONFIG_PATH", robot_path))

    def test_local_default_and_named_dataset(self):
        self.path.write_text('{"target_toy": "random"}')
        local = load_dataset_config()
        self.assertEqual(local, DatasetConfig("", "picky-plush", True))
        with self.assertRaisesRegex(ValueError, "username"):
            DatasetHub(local, local.root)
        self.path.write_text('{"huggingface":{"username":"alice","dataset_name":"toys","private":false}}')
        cfg = load_dataset_config()
        self.assertEqual(cfg.root, self.path.parent / "outputs/toys")
        self.assertEqual(cfg.repo_id, "alice/toys")
        self.assertFalse(cfg.private)

    def test_bad_settings(self):
        for bad in [
            {"private": "false"},
            {"username": "aa/bb"},
            {"dataset_name": ".."},
            {"dataset_name": ""},
        ]:
            self.path.write_text(json.dumps({"huggingface": bad}))
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "config.json"):
                load_dataset_config()

    def test_record_flushes_before_upload_and_retry_needs_no_leader(self):
        self.path.write_text('{"huggingface":{"username":"alice"}}')
        events = []

        @contextmanager
        def session(*args):
            yield SimpleNamespace(counts={"bunny": 1})
            events.append("flushed")

        with (
            patch("dataset.main.use_mjpython") as viewer_launcher,
            patch("dataset.main.DatasetHub") as hub,
            patch("dataset.main.Recording", side_effect=session),
            patch("dataset.main.PickyTask") as task,
            patch("dataset.main.Teleop"),
            patch("dataset.main.open_leader") as leader,
            patch("dataset.main.show", side_effect=KeyboardInterrupt),
            patch("builtins.input") as prompt,
            patch("sys.argv", ["main.py", "--record"]),
        ):
            hub.return_value.repo_id = "alice/picky-plush"
            hub.return_value.private = True
            prompt.side_effect = lambda _: events.append("prompted") or "y"
            hub.return_value.prepare.side_effect = lambda: events.append("checked")
            hub.return_value.upload.side_effect = lambda: events.append("uploaded")
            leader.return_value.__exit__.side_effect = lambda *args: events.append("disconnected")
            main.main()
            viewer_launcher.assert_called_once_with("-m", "dataset.main", "--record")
            self.assertEqual(events, ["checked", "disconnected", "flushed", "prompted", "uploaded"])
            self.assertIn("alice/picky-plush", prompt.call_args.args[0])
            self.assertIn("private", prompt.call_args.args[0])
            with patch("sys.argv", ["main.py", "--upload"]):
                main.main()
            self.assertEqual(hub.return_value.upload.call_count, 2)
            viewer_launcher.assert_called_once()
            task.assert_called_once()
            leader.assert_called_once()
            with patch("sys.argv", ["main.py", "--record", "--local-only"]):
                main.main()
            self.assertEqual(hub.call_count, 2)
            prompt.assert_called_once()

    def test_record_skips_upload_unless_explicitly_confirmed(self):
        self.path.write_text('{"huggingface":{"username":"alice"}}')
        with (
            patch.dict("os.environ", MJPYTHON_BIN="mock"),
            patch("sys.argv", ["main.py", "--record"]),
            patch("dataset.main.DatasetHub") as hub,
            patch("dataset.main.Recording") as session,
            patch("dataset.main.PickyTask"),
            patch("dataset.main.Teleop"),
            patch("dataset.main.open_leader"),
            patch("dataset.main.show"),
            patch("builtins.input") as prompt,
        ):
            hub.return_value.private = False
            hub.return_value.root = self.path.parent / "local data"
            recording = session.return_value.__enter__.return_value
            recording.counts = {}
            main.main()
            prompt.assert_not_called()
            recording.counts = {"bunny": 2}
            for response in ["", "n", "wrong", EOFError(), KeyboardInterrupt(), OSError()]:
                with self.subTest(response=response):
                    prompt.side_effect = [response]
                    main.main()
                    self.assertIn("PUBLIC", prompt.call_args.args[0])
                    self.assertIn("[y/N]", prompt.call_args.args[0])
                    hub.return_value.upload.assert_not_called()
            prompt.side_effect = [" Yes "]
            main.main()
            hub.return_value.upload.assert_called_once()
            prompt.reset_mock()
            self.path.write_text('{"target_toy":"random"}')
            main.main()
            prompt.assert_not_called()
            hub.return_value.upload.assert_called_once()


def sibling(name, data):
    if name.endswith((".mp4", ".parquet")):
        return RepoSibling(name, len(data), lfs=BlobLfsInfo(len(data), sha256(data).hexdigest(), 130))
    return RepoSibling(name, len(data), blob_id=git_hash(data))


class TestDatasetHub(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # No device or GL context. Encode actual video and Parquet files in a temporary directory.
        tmp = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.one, cls.two = tmp / "one", tmp / "two"
        cls.config = DatasetConfig("alice", "plush", True)
        task = PickyTask()
        data = task.data
        frames = [(data.qpos.copy(), data.ctrl.copy(), data.ctrl.copy())] * 4
        with patch("sim.camera.mj.Renderer") as renderer:
            renderer.return_value.__enter__.return_value.render.return_value = np.zeros(
                (demos.HEIGHT, demos.WIDTH, 3), dtype=np.uint8
            )
            for index, toy in enumerate(demos.TOYS[:2]):
                demos.save_success(
                    cls.two, task.model, toy, index, frames, lambda _: None, cls.config.repo_id
                )
                if not index:
                    shutil.copytree(cls.two, cls.one)

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / "restored"
        self.api = Mock(spec=HfApi)
        self.enterContext(patch("dataset.dataset_hub.HfApi", return_value=self.api))
        self.hub = DatasetHub(self.config, self.root)
        self.files = {}
        self.private = True
        self.head = "a" * 40
        self.api.dataset_info.side_effect = self.info
        self.api.list_repo_refs.return_value.tags = []
        self.api.create_commit.side_effect = self.commit
        self.api.snapshot_download.side_effect = self.download

    def info(self, *args, **kwargs):
        return SimpleNamespace(
            sha=self.head, private=self.private, siblings=[sibling(k, v) for k, v in self.files.items()]
        )

    def commit(self, repo_id, *, operations, parent_commit, **kwargs):
        self.assertEqual(repo_id, self.config.repo_id)
        self.assertEqual(parent_commit, self.head)
        for op in operations:
            with op.as_file() as stream:
                self.files[op.path_in_repo] = stream.read()
        self.head = "b" * 40
        return SimpleNamespace(oid=self.head)

    def download(self, repo_id, *, local_dir, revision, allow_patterns, **kwargs):
        self.assertEqual(revision, self.head)
        for name in allow_patterns:
            path = Path(local_dir) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.files[name])

    def test_create_restore_and_append(self):
        not_found = RepositoryNotFoundError(
            "Missing", response=httpx.Response(404, request=httpx.Request("GET", "https://example.invalid/"))
        )
        self.api.dataset_info.side_effect = [not_found, self.info(), SimpleNamespace(sha="b" * 40)]
        shutil.copytree(self.one, self.root)
        (self.root / "config.json").write_text("must stay local")
        self.hub.upload()
        self.api.create_repo.assert_called_once_with(
            "alice/plush", repo_type="dataset", private=True, exist_ok=False
        )
        self.assertEqual(set(self.files), dataset_files(self.one) | {"README.md"})
        self.api.create_tag.assert_called_once_with(
            "alice/plush", tag="v3.0", revision=self.head, repo_type="dataset"
        )
        self.api.dataset_info.side_effect = self.info
        other = DatasetHub(self.config, self.root.parent / "other")
        other.prepare()
        self.assertEqual(demos.saved_counts(other.root).total(), 1)
        DatasetHub(self.config, self.two).upload()
        operations = self.api.create_commit.call_args.kwargs["operations"]
        self.assertEqual(
            {op.path_in_repo for op in operations},
            (dataset_files(self.two) - dataset_files(self.one)) | MUTABLE,
        )
        self.hub.prepare()
        self.assertEqual(demos.saved_counts(self.root).total(), 2)
        self.assertEqual((self.root / "config.json").read_text(), "must stay local")
        self.hub.upload()
        self.assertEqual(self.api.create_commit.call_count, 2)

    def test_change_visibility_without_reupload(self):
        self.files = {name: (self.one / name).read_bytes() for name in dataset_files(self.one)}
        self.api.list_repo_refs.return_value.tags = [SimpleNamespace(name="v3.0", target_commit=self.head)]
        self.api.update_repo_settings.side_effect = lambda *args, **kw: setattr(
            self, "private", kw["private"]
        )
        for private in (False, True):
            DatasetHub(DatasetConfig("alice", "plush", private), self.one).upload()
            self.assertEqual(self.private, private)
        self.api.create_commit.assert_not_called()
        self.api.delete_tag.assert_not_called()

    def test_conflict_and_incomplete_download_do_not_overwrite(self):
        self.files = {name: (self.one / name).read_bytes() for name in dataset_files(self.one)}
        self.files[next(n for n in self.files if n.endswith(".mp4"))] = b"other"
        with self.assertRaisesRegex(ValueError, "conflict"):
            DatasetHub(self.config, self.two).upload()
        self.api.create_commit.assert_not_called()
        self.api.snapshot_download.side_effect = ConnectionError("offline")
        with self.assertRaisesRegex(ConnectionError, "offline"):
            self.hub.prepare()
        self.assertFalse(self.root.exists())

    def test_invalid_local_or_inaccessible_hub(self):
        shutil.copytree(self.one, self.root)
        self.api.dataset_info.side_effect = RepositoryNotFoundError(
            "Auth", response=httpx.Response(401, request=httpx.Request("GET", "https://example.invalid/"))
        )
        with self.assertRaises(RepositoryNotFoundError):
            self.hub.upload()
        self.api.create_repo.assert_not_called()
        next(self.root.glob("videos/**/*.mp4")).write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "empty"):
            self.hub.upload()
        self.api.create_commit.assert_not_called()

    def test_interrupted_upload_can_retry_from_unchanged_local_files(self):
        shutil.copytree(self.one, self.root)
        self.api.create_commit.side_effect = ConnectionError("offline")
        with self.assertRaisesRegex(ConnectionError, "offline"):
            self.hub.upload()
        self.assertEqual(demos.saved_counts(self.root).total(), 1)
        self.assertFalse(self.files)
        self.api.create_commit.side_effect = self.commit
        self.hub.upload()
        self.assertEqual(set(self.files), dataset_files(self.one) | {"README.md"})

    def test_racing_remote_update_does_not_move_version_tag(self):
        self.api.list_repo_refs.return_value.tags = [SimpleNamespace(name="v3.0", target_commit=self.head)]
        self.api.dataset_info.side_effect = [self.info(), SimpleNamespace(sha="c" * 40)]
        with self.assertRaisesRegex(RuntimeError, "revision changed"):
            DatasetHub(self.config, self.one).upload()
        self.api.delete_tag.assert_not_called()
        self.api.create_tag.assert_not_called()
