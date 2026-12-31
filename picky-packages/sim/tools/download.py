"""Fetch the original plush GLBs and the pinned MuJoCo Menagerie SO-101 model."""

import concurrent.futures
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
REV = "3abca2e302625cec9429c49806121ea2855cef81"
SO101 = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REV}/robotstudio_so101"
PLUSH = "https://vinish-models.pages.dev/teddy-bears-and-plush"
NAMES = (
    "patchwork-teddy-bear",
    "giant-teddy-bear",
    "panda-plush",
    "bunny-plush",
    "elephant-plush",
    "unicorn-plush",
    "dinosaur-plush",
    "octopus-plush",
    "whale-plush",
    "fox-plush",
    "penguin-plush",
    "sleepy-cat-plush",
)


def fetch(item):
    url, path = item
    if path.is_file() and path.stat().st_size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "90", url, "-o", tmp], check=True)
    if path.suffix == ".glb" and tmp.read_bytes()[:4] != b"glTF":
        raise ValueError(f"Expected binary glTF at {url}")
    if path.suffix == ".stl" and tmp.stat().st_size < 512:
        raise ValueError(f"Expected STL at {url}")
    tmp.replace(path)
    print(path.relative_to(ASSETS), path.stat().st_size, flush=True)


def main():
    robot = ASSETS / "so101"
    fetch((f"{SO101}/so101.xml", robot / "so101.xml"))
    files = ["LICENSE", "README.md", "CHANGELOG.md", "scene.xml", "scene_box.xml", "so101.png"]
    files += [
        "assets/" + mesh.attrib["file"] for mesh in ET.parse(robot / "so101.xml").findall("asset/mesh")
    ]
    queue = [(f"{PLUSH}/{name}.glb", ASSETS / "source" / f"{name}.glb") for name in NAMES]
    queue.extend((f"{SO101}/{name}", robot / name) for name in files)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, queue))


if __name__ == "__main__":
    main()
