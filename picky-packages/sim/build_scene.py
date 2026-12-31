"""Build the portable MJCF and settle the twelve rigid toys with MuJoCo."""

import argparse
import json
import math
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import mujoco as mj
import numpy as np

from .camera import THIRD_CAMERA
from .robot import DEFAULT_READY_POSE_DEG, ready_pose_from_degrees, set_ready_pose

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SCENE = ROOT / "scene.xml"
PLUSH = ASSETS / "plush"
CATALOG = json.loads((PLUSH / "catalog.json").read_text())
# Metres, +Y away from the robot, +X right, +Z up.
LEFT, RIGHT, FRONT, BACK = -0.110, 0.110, 0.12, 0.34
DIV_X, DIV_Y = 0.004, 0.234
WALL, FLOOR, RIM, BIN_RIM = 0.005, 0.005, 0.070, 0.113
THIRD = THIRD_CAMERA
THIRD_TILT_DEG = 20  # From vertical, toward the tripod.

# Each row specifies a drop point, yaw, backward tilt, longest dimension and layer.
# Position and length in mm, angles in degrees, bottom layer first.
DROPS = [
    ("giant-teddy-bear", -56, 293, -4, 72, 87, 0),
    ("sleepy-cat-plush", -55, 218, 5, 0, 80, 1),
    ("octopus-plush", -67, 166, -24, 0, 82, 0),
    ("elephant-plush", 0, 170, 0, 45, 78, 1),
    ("whale-plush", 71, 171, 6, 0, 92, 0),
    ("dinosaur-plush", -57, 289, -15, 40, 95, 2),
    ("unicorn-plush", -37, 216, 54, 24, 94, 3),
    ("penguin-plush", 65, 178, -22, 65, 87, 2),
    ("fox-plush", -63, 168, -23, 78, 88, 2),
    ("panda-plush", -57, 291, 16, 65, 88, 4),
    ("bunny-plush", -56, 234, -24, 73, 90, 5),
    ("patchwork-teddy-bear", 4, 170, 18, 69, 90, 4),
]


def vec(seq):
    return " ".join(f"{x:.10g}" for x in seq)


def box(parent, name, pos, size, mat, physical=True):
    attrs = {} if physical else {"contype": "0", "conaffinity": "0", "group": "2"}
    return ET.SubElement(
        parent,
        "geom",
        name=name,
        pos=vec(pos),
        type="box",
        size=vec(np.array(size) / 2),
        material=mat,
        **attrs,
    )


def tube(parent, start, end, radius, mat, kind="cylinder"):
    ET.SubElement(
        parent,
        "geom",
        type=kind,
        fromto=vec((*start, *end)),
        size=str(radius),
        material=mat,
        group="2",
        contype="0",
        conaffinity="0",
    )


def camera(parent, name, pos, target, fovy, up_hint=(0, 0, 1)):
    back = np.subtract(pos, target)
    back /= np.linalg.norm(back)
    right = np.cross(up_hint, back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    ET.SubElement(parent, "camera", name=name, pos=vec(pos), xyaxes=vec((*right, *up)), fovy=str(fovy))
    return right, up, back


def studio(root, world, assets):
    visual = root.find("visual")
    ET.SubElement(
        visual, "global", offwidth="1600", offheight="1200", azimuth="114", elevation="-38", fovy="40"
    )
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="4")
    ET.SubElement(visual, "map", znear=".002", zfar="12", shadowscale="1.1", fogstart="11", fogend="12")
    ET.SubElement(visual, "headlight", ambient=".45 .45 .47", diffuse=".18 .18 .18", specular=".12 .12 .12")
    ET.SubElement(root, "statistic", center="0.03 0.145 0.145", extent=".76")
    ET.SubElement(
        world,
        "light",
        pos="-.58 -.32 1.55",
        dir=".35 .29 -1",
        cutoff="36",
        diffuse=".40 .38 .36",
        specular=".2 .2 .2",
    )
    ET.SubElement(
        world,
        "light",
        pos=".5 .56 .78",
        dir="-.45 -.35 -.8",
        castshadow="false",
        diffuse=".17 .19 .21",
        specular=".1 .1 .1",
    )
    ET.SubElement(
        assets,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".42 .52 .6",
        rgb2=".56 .65 .72",
        width="256",
        height="1536",
    )
    colors = {
        "worktop": ".72 .77 .80",
        "backdrop": ".52 .61 .71",
        "edge": ".16 .21 .26",
        "basket": ".07 .45 .49",
        "lip": ".18 .68 .67",
        "liner": ".60 .81 .79",
        "bin": ".88 .31 .10",
        "bin_lip": "1 .56 .17",
        "bin_liner": "1 .78 .49",
        "carbon": ".095 .12 .155",
        "rubber": ".045 .055 .065",
        "metal": ".49 .56 .61",
        "glass": ".12 .31 .45",
    }
    for name, rgb in colors.items():
        ET.SubElement(assets, "material", name=name, rgba=rgb + " 1", specular=".15", shininess=".32")
    assets.find("material[@name='backdrop']").set("emission", ".28")
    box(world, "table", (0, 0.14, -0.014), (1.04, 0.88, 0.028), "worktop")
    box(world, "table_edge", (0, 0.14, -0.036), (1.035, 0.875, 0.016), "edge", False)
    box(world, "studio_floor", (0, 0, -0.19), (8, 8, 0.02), "backdrop", False)
    box(world, "studio_back", (0.87, 0, 0.72), (0.01, 3, 2), "backdrop", False)
    box(world, "studio_side", (0, 1.18, 0.72), (3, 0.01, 2), "backdrop", False)
    for x in (-0.455, 0.455):
        for y in (-0.235, 0.515):
            tube(world, (x, y, -0.18), (x, y, -0.039), 0.023, "edge")
    camera(world, "workcell", (-0.99, -0.53, 1.43), (0.05, 0.135, 0.309), 30.5)
    camera(world, "overview", (-0.59, -0.28, 0.61), (0, 0.138, 0.123), 37)
    camera(world, "basket_view", (-0.16, 0.032, 0.56), (0, 0.229, 0.054), 36)


def add_bins(world):
    # The divider belongs to the higher bin. There is no hidden floor or wall
    # across its opening, and the L-shaped basket never overlaps its interior.
    def panel(name, x0, x1, y0, y1, h, mat, trim=None):
        center = ((x0 + x1) / 2, (y0 + y1) / 2)
        box(world, name, (*center, h / 2), (x1 - x0, y1 - y0, h), mat)
        if trim:
            box(
                world,
                name + "_rim",
                (*center, h - 0.0028),
                (x1 - x0 + 0.001, y1 - y0 + 0.001, 0.006),
                trim,
                False,
            )

    a, b, c, d, x, y, t = LEFT, RIGHT, FRONT, BACK, DIV_X, DIV_Y, WALL
    panel("basket_floor", a + t, b - t, c + t, y, FLOOR, "liner")
    panel("basket_rear_floor", a + t, x, y, d - t, FLOOR, "liner")
    panel("bin_floor", x + t, b - t, y + t, d - t, FLOOR, "bin_liner")
    for name, bounds in [
        ("near", (a, b, c, c + t)),
        ("left", (a, a + t, c + t, d)),
        ("far", (a + t, x, d - t, d)),
        ("right", (b - t, b, c + t, y)),
    ]:
        panel("basket_" + name, *bounds, RIM, "basket", "lip")
    for name, bounds in [
        ("near", (x, b, y, y + t)),
        ("left", (x, x + t, y + t, d)),
        ("far", (x + t, b, d - t, d)),
        ("right", (b - t, b, y + t, d - t)),
    ]:
        panel("bin_" + name, *bounds, BIN_RIM, "bin", "bin_lip")


def add_tripod(world):
    # Visual stand outside the bin. The camera starts at the front of its lens.
    stand = ET.SubElement(world, "body", name="tripod")
    x, y = 0.242, 0.014
    for angle in (0.25, 2.344, 4.439):
        step = np.array([math.cos(angle), math.sin(angle), 0.0])
        top = np.array([x, y, 0.238])
        foot = np.array([x, y, 0.008]) + step * 0.108
        tube(stand, top, foot, 0.0058, "carbon")
        tube(stand, top + 0.6 * (foot - top), top + 0.65 * (foot - top), 0.007, "metal")
        tube(stand, (x, y, 0.133), top + 0.61 * (foot - top), 0.002, "metal")
        tube(stand, foot, foot + 0.056 * (top - foot), 0.008, "rubber", "capsule")
    for z0, z1, r, mat in [
        (0.12, 0.26, 0.012, "rubber"),
        (0.25, 0.49, 0.008, "carbon"),
        (0.475, 0.50, 0.011, "metal"),
        (0.50, 0.71, 0.0065, "carbon"),
        (0.69, 0.723, 0.015, "rubber"),
    ]:
        tube(stand, (x, y, z0), (x, y, z1), r, mat)
    # Keep +Y pointing up on screen while moving the lens toward the stand.
    target = np.array([0.0, 0.14, RIM])
    direction = np.array([x, y]) - target[:2]
    height = 0.65
    offset = (height - target[2]) * math.tan(math.radians(THIRD_TILT_DEG))
    pos = np.append(target[:2] + offset * direction / np.linalg.norm(direction), height)
    right, up, back = camera(stand, THIRD, pos, target, 46, up_hint=(0, 1, 0))
    mount = pos + 0.036 * back
    pivot = (*mount[:2], 0.707)
    tube(stand, (x, y, 0.707), pivot, 0.007, "carbon", "capsule")
    tube(stand, pivot, mount, 0.008, "metal")
    housing = box(stand, "camera_body", mount, (0.063, 0.038, 0.03), "carbon", False)
    housing.set("xyaxes", vec((*right, *up)))
    tube(stand, pos + 0.002 * back, mount, 0.013, "rubber")
    tube(stand, pos + 0.005 * back, pos + 0.009 * back, 0.0133, "metal")
    led = box(stand, "camera_led", mount - 0.032 * right, (0.0015, 0.011, 0.003), "lip", False)
    led.set("xyaxes", vec((*right, *up)))
    tube(stand, pos + 0.001 * back, pos + 0.004 * back, 0.010, "glass")


def add_toy(assets, world, drop):
    name, x, y, yaw, tilt, longest, layer = drop
    scale = longest / 1000 / max(CATALOG[name]["extent_m"])
    a, b = np.deg2rad([yaw / 2, -tilt / 2])
    quat = (np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a) * np.sin(b), np.sin(a) * np.cos(b))
    body = ET.SubElement(
        world, "body", name=name, pos=vec((x / 1000, y / 1000, 0.132 + layer * 0.105)), quat=vec(quat)
    )
    ET.SubElement(body, "freejoint", name=name + "_free")
    parts = ET.parse(PLUSH / name / "materials.xml").getroot()
    for asset in parts:
        if "file" in asset.attrib:
            asset.set("file", f"assets/plush/{name}/" + asset.get("file"))
        assets.append(asset)
        if asset.tag != "mesh":
            continue
        asset.set("scale", vec([scale] * 3))
        key = asset.get("name")
        if "vertex" in asset.attrib:
            ET.SubElement(
                body,
                "geom",
                type="mesh",
                mesh=key,
                group="3",
                rgba=".2 .45 .8 0",
                density="360",
                condim="4",
                friction="1.0 .002 .0002",
                solref=".006 1",
                solimp=".92 .98 .001",
            )
        else:
            ET.SubElement(
                body,
                "geom",
                type="mesh",
                mesh=key,
                material=key,
                group="2",
                mass="0",
                contype="0",
                conaffinity="0",
            )


def make_xml():
    root = ET.parse(ASSETS / "so101/so101.xml").getroot()
    root.set("model", "Picky / SO-101")
    root.find("compiler").attrib.pop("meshdir")
    root.find("option").attrib.update(timestep=".002", iterations="35", impratio="35")
    world, assets = root.find("worldbody"), root.find("asset")
    world.find("body").set("quat", "1 0 0 1")
    for mesh in assets.findall("mesh"):
        mesh.set("file", "assets/so101/assets/" + mesh.get("file"))
    for cls in ("collision", "collision_gripper", "collision_gripper_mesh"):
        root.find(f".//default[@class='{cls}']/geom").set("rgba", "0 0 0 0")
    studio(root, world, assets)
    add_bins(world)
    add_tripod(world)
    for drop in DROPS:
        add_toy(assets, world, drop)
    return root


def compile_xml(root):
    source = deepcopy(root)
    for asset in source.findall("asset/*[@file]"):
        asset.set("file", str(ROOT / asset.get("file")))
    return mj.MjModel.from_xml_string(ET.tostring(source, encoding="unicode"))


def build(ready_pose_deg=DEFAULT_READY_POSE_DEG):
    root = make_xml()
    # Use tall guides only during loading so toys cannot bounce out on landing.
    loader = deepcopy(root)
    for geom in loader.findall("worldbody/geom"):
        if geom.get("name", "").split("_")[0] in ("basket", "bin") and geom.get("name").endswith(
            ("near", "far", "left", "right")
        ):
            for attr in ("size", "pos"):
                geom.set(attr, " ".join(geom.get(attr).split()[:2] + [".36"]))
    model = compile_xml(loader)
    data = mj.MjData(model)
    # Park the robot away from the drop paths while gravity settles the pile.
    data.qpos[:6] = data.ctrl[:] = (1.7, -1.35, 0.4, 1.3, -1.57, 0.7)
    mj.mj_step(model, data, nstep=1500)
    pile = data.qpos.copy()
    model = compile_xml(root)
    data = mj.MjData(model)
    data.qpos[:] = pile
    ready = ready_pose_from_degrees(model, ready_pose_deg)
    set_ready_pose(data, ready)
    mj.mj_step(model, data, nstep=3500)
    if not np.isfinite(data.qpos).all() or data.warning.number.any():
        raise RuntimeError("Unstable pile. Check drop heights or object sizes.")
    for name in CATALOG:
        x, y, z = data.body(name).xipos
        if not (LEFT < x < RIGHT and FRONT < y < BACK and z > 0) or (x >= DIV_X and y >= DIV_Y):
            raise RuntimeError(f"{name} did not settle in the basket")
        pose = data.joint(name + "_free").qpos
        print(name, "mm", np.round(pose[:3] * 1000, 1), "g", round(model.body(name).mass[0] * 1000, 1))
        body = root.find(f"worldbody/body[@name='{name}']")
        body.set("pos", vec(pose[:3]))
        body.set("quat", vec(pose[3:]))
    set_ready_pose(data, ready)
    ET.SubElement(ET.SubElement(root, "keyframe"), "key", name="ready", qpos=vec(data.qpos), ctrl=vec(data.ctrl))
    ET.indent(root)
    root_xml = ET.tostring(root, encoding="unicode")
    SCENE.write_text(
        "<!-- Generated by build_scene.py. Robot from MuJoCo Menagerie, Apache-2.0. See CREDITS.md. -->\n"
        + root_xml
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Read ready_pose_deg from a JSON file")
    args = parser.parse_args()
    if args.config is None:
        build()
        return
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            parser.error(f"{args.config} must contain a JSON object")
        build(config.get("ready_pose_deg"))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
