"""Validate a completed Picky recording and enumerate only LeRobot dataset files."""

from collections import Counter
from pathlib import Path

from .demonstrations import THIRD, WRIST, saved_counts

MUTABLE = {"meta/info.json", "meta/stats.json", "meta/tasks.parquet"}


def dataset_files(root: Path) -> set[str]:
    """Return safe Hub paths, rejecting partial saves and unexpected shards."""
    from datasets.exceptions import DatasetGenerationError

    try:
        if root.is_symlink() or not root.is_dir():
            raise ValueError(f"Invalid dataset directory: {root}")
        files = set()
        for folder in ("meta", "data", "videos"):
            base = root / folder
            if base.is_symlink():
                raise ValueError(f"Symlink in dataset: {base}")
            for path in base.rglob("*"):
                if path.is_symlink():
                    raise ValueError(f"Symlink in dataset: {path}")
                name = path.relative_to(root).as_posix()
                if name in MUTABLE or path.suffix in {".parquet", ".mp4"}:
                    if not path.is_file() or not path.stat().st_size:
                        raise ValueError(f"Invalid or empty dataset file: {name}")
                    files.add(name)
        if not MUTABLE <= files or not saved_counts(root):
            raise ValueError(f"Missing metadata or no saved episodes in {root}")
        _validate_shards(root, files)
        return files
    except (OSError, LookupError, TypeError, AttributeError, RuntimeError, DatasetGenerationError) as exc:
        raise ValueError(f"Invalid dataset in {root}: {exc}") from exc


def _validate_shards(root, files):
    from lerobot.datasets import io_utils, utils
    from lerobot.datasets.dataset_metadata import CODEBASE_VERSION

    info = io_utils.load_info(root)
    if info.codebase_version != CODEBASE_VERSION:
        raise ValueError(f"Expected a LeRobot {CODEBASE_VERSION} dataset in {root}")
    if info.data_path != utils.DEFAULT_DATA_PATH or info.video_path != utils.DEFAULT_VIDEO_PATH:
        raise ValueError(f"Unexpected LeRobot path templates in {root}")
    tasks = io_utils.load_tasks(root)
    if tasks["task_index"].tolist() != list(range(info.total_tasks)) or not io_utils.load_stats(root):
        raise ValueError(f"Invalid task table or statistics in {root}")

    # Build all paths from trusted templates, never arbitrary metadata strings.
    templates = {"data": utils.DEFAULT_DATA_PATH, "meta/episodes": utils.DEFAULT_EPISODES_PATH}
    for key in (THIRD, WRIST):
        templates[f"videos/{key}"] = utils.DEFAULT_VIDEO_PATH.replace("{video_key}", key)
    rows = Counter()
    previous = {}
    offset = 0
    for index, episode in enumerate(io_utils.load_episodes(root)):
        length = episode["length"]
        if (
            episode["episode_index"] != index
            or length <= 0
            or episode["tasks"][0] not in tasks.index
            or episode["dataset_from_index"] != offset
            or episode["dataset_to_index"] != offset + length
        ):
            raise ValueError(f"Inconsistent episode {index} in {root}")
        offset += length
        for group, template in templates.items():
            chunk, file = episode[f"{group}/chunk_index"], episode[f"{group}/file_index"]
            if (chunk, file) < previous.get(group, (0, 0)) or not 0 <= file < info.chunks_size:
                raise ValueError(f"Invalid {group} indices in episode {index}")
            previous[group] = chunk, file
            name = template.format(chunk_index=chunk, file_index=file)
            rows[name] += 1 if group == "meta/episodes" else length
    if offset != info.total_frames or files != MUTABLE | rows.keys():
        raise ValueError(f"Missing or orphan shards or inconsistent frame count in {root}")
    for name, count in rows.items():
        if name.endswith(".parquet") and io_utils.get_parquet_num_frames(root / name) != count:
            raise ValueError(f"Incomplete shard: {name}")
