"""Sync completed LeRobot episodes with one Hugging Face dataset on main."""

import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from httpx import HTTPError
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
from huggingface_hub.utils.sha import git_hash, sha_fileobj

from .dataset_files import MUTABLE, dataset_files
from .settings import DatasetConfig

SYNC_ERRORS = (HTTPError, OSError, RuntimeError, ValueError)

# Only download this recorder's layout. Never trust arbitrary filenames from a repository.
SHARD = re.compile(
    r"(?:(?:data|meta/episodes)/chunk-[0-9]+/file-[0-9]+\.parquet|"
    r"videos/observation\.images\.(?:third_cam|wrist_cam)/chunk-[0-9]+/file-[0-9]+\.mp4)"
)


def matches(path, entry):
    if path.stat().st_size != entry.size:
        return False
    if entry.lfs:
        with path.open("rb") as stream:
            return sha_fileobj(stream).hex() == entry.lfs.sha256
    return git_hash(path.read_bytes()) == entry.blob_id


def remote_files(info):
    files = {}
    for entry in info.siblings:
        name = entry.rfilename
        if name in MUTABLE or SHARD.fullmatch(name):
            files[name] = entry
        elif name.startswith(("meta/", "data/", "videos/")):
            raise ValueError(f"Unexpected dataset file on Hub: {name}")
    if not files:
        if any(s.rfilename not in ("README.md", ".gitattributes") for s in info.siblings):
            raise ValueError("The Hub repository does not contain a Picky dataset.")
    elif not MUTABLE.issubset(files):
        raise ValueError("Incomplete metadata on Hub.")
    return files


class DatasetHub:
    def __init__(self, config: DatasetConfig, root: Path):
        if not config.username:
            raise ValueError("Set huggingface.username in config.json to enable uploads.")
        self.repo_id = config.repo_id
        self.private = config.private
        self.root = root
        self.api = HfApi(token=True)  # Uses HF_TOKEN or the token stored by hf auth login.

    def _info(self):
        try:
            info = self.api.dataset_info(self.repo_id, files_metadata=True)
        except RepositoryNotFoundError as exc:
            if isinstance(exc, GatedRepoError) or exc.response is None or exc.response.status_code != 404:
                raise
            return None
        if not info.sha or info.siblings is None:
            raise ValueError(f"Missing Hub revision or file list for {self.repo_id}")
        return info

    def _compare(self, info, local, *, pull):
        """One resume creates new immutable shards. Only allow a shared, identical prefix."""
        remote = remote_files(info)
        if not remote:
            return set()
        old = set(remote)
        common = (local & old) - MUTABLE
        if not (old <= local or local <= old):
            raise ValueError("Local and Hub episode histories diverged. Use a separate --dataset-dir.")
        for name in common | (MUTABLE if old == local else set()):
            if not matches(self.root / name, remote[name]):
                raise ValueError(f"Local and Hub histories conflict at {name}. No overwrite performed.")
        if old == local:
            return old
        if old > local and not pull:
            raise ValueError("The Hub dataset is ahead. Run --record to resume the latest revision first.")

        # Reconstruct the remote revision without redownloading shared data or videos.
        # Validate it before changing local files or publishing an extension.
        self.root.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.root.parent) as tmp:
            stage = Path(tmp) / "snapshot"
            needed = old - common
            self.api.snapshot_download(
                self.repo_id,
                repo_type="dataset",
                revision=info.sha,
                local_dir=stage,
                allow_patterns=sorted(needed),
            )
            for name in needed:
                if not matches(stage / name, remote[name]):
                    raise ValueError(f"Incomplete Hub download: {name}")
            for name in common:
                path = stage / name
                path.parent.mkdir(exist_ok=True, parents=True)
                os.link(self.root / name, path)
            if dataset_files(stage) != old:
                raise ValueError("Invalid Hub dataset snapshot.")
            if local:
                from lerobot.datasets.io_utils import load_tasks

                local_tasks, hub_tasks = load_tasks(self.root), load_tasks(stage)
                prior, latest = (local_tasks, hub_tasks) if old > local else (hub_tasks, local_tasks)
                if not prior.equals(latest.iloc[: len(prior)]):
                    raise ValueError("Local and Hub task indices conflict.")
            if old > local:
                if not self.root.exists():
                    stage.rename(self.root)
                else:
                    # Install immutable files first and publish the new episode count last.
                    for name in sorted(needed, key=lambda key: (key == "meta/info.json", key in MUTABLE)):
                        dest = self.root / name
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        (stage / name).replace(dest)
                print(f"Resumed {self.repo_id} in {self.root}", flush=True)
        return old

    def prepare(self):
        """Read-only Hub preflight before opening the serial port."""
        print(f"Checking Hugging Face dataset {self.repo_id} ...", flush=True)
        local = dataset_files(self.root) if self.root.exists() else set()
        info = self._info()
        if info is not None:
            self._compare(info, local, pull=True)

    def upload(self):
        """Publish only new shards and mutable metadata, after the local writer has stopped."""
        from lerobot.datasets.utils import create_lerobot_dataset_card

        local = dataset_files(self.root)
        info = self._info()
        if info is None:
            # Never treat a permission error or a racing creator as an empty dataset.
            self.api.create_repo(self.repo_id, repo_type="dataset", private=self.private, exist_ok=False)
            info = self._info()
            if info is None:
                raise RuntimeError(f"Cannot read the new Hub repository {self.repo_id}")
        old = self._compare(info, local, pull=False)
        if info.private != self.private:
            self.api.update_repo_settings(self.repo_id, repo_type="dataset", private=self.private)
            updated = self._info()
            if updated is None or updated.private != self.private or updated.sha != info.sha:
                raise RuntimeError("Hub visibility or revision changed. Check the repository and retry.")
        revision = info.sha
        if local != old:
            paths = sorted((local - old) | MUTABLE)
            operations = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=self.root / p) for p in paths]
            if not any(s.rfilename == "README.md" for s in info.siblings):
                card = create_lerobot_dataset_card(
                    repo_id=self.repo_id,
                    dataset_description="SO-101 demonstrations in MuJoCo with two synchronized camera views.",
                    dataset_structure="See [meta/info.json](meta/info.json) for features and episode counts.",
                )
                operations.append(
                    CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(card).encode())
                )
            print(f"Uploading {self.repo_id} ...", flush=True)
            # LeRobotDataset.push_to_hub does not expose the optimistic parent revision check.
            commit = self.api.create_commit(
                self.repo_id,
                repo_type="dataset",
                operations=operations,
                parent_commit=info.sha,
                commit_message="Append Picky SO-101 demonstrations",
            )
            revision = commit.oid
        self._tag(revision)
        visibility = "private" if self.private else "public"
        print(f"Synced https://huggingface.co/datasets/{self.repo_id} ({visibility})", flush=True)

    def _tag(self, revision):
        """Keep the version selected by LeRobot readers on the latest uploaded commit."""
        from lerobot.datasets.dataset_metadata import CODEBASE_VERSION

        refs = self.api.list_repo_refs(self.repo_id, repo_type="dataset")
        tag = next((t for t in refs.tags if t.name == CODEBASE_VERSION), None)
        if tag and tag.target_commit == revision:
            return
        if self.api.dataset_info(self.repo_id).sha != revision:
            raise RuntimeError("Hub revision changed during upload. Check the dataset before retrying.")
        if tag:
            self.api.delete_tag(self.repo_id, tag=CODEBASE_VERSION, repo_type="dataset")
        self.api.create_tag(self.repo_id, tag=CODEBASE_VERSION, revision=revision, repo_type="dataset")
