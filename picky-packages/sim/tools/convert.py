"""Convert the twelve Vinish GLBs to OBJ, MTL, base color PNGs and MJCF materials.

The source pack uses a single identity node per file, interleaved float32
attributes and uint16 indices. Fail explicitly if the input format changes.
"""

import io
import json
import struct
import xml.etree.ElementTree as ET

import numpy as np
import vhacdx
from download import ASSETS, NAMES
from PIL import Image


def values(seq):
    return " ".join(f"{v:.8g}" for v in seq)


def load(path):
    raw = path.read_bytes()
    magic, version, size, n, kind = struct.unpack_from("<4sIII4s", raw)
    if (magic, version, size, kind) != (b"glTF", 2, len(raw), b"JSON"):
        raise ValueError(path)
    doc = json.loads(raw[20 : 20 + n])
    if len(doc["nodes"]) != 1 or set(doc["nodes"][0]) != {"mesh", "name"}:
        raise ValueError(f"Unexpected node transform: {path}")
    data = memoryview(raw)[28 + n :]

    def accessor(idx):
        a = doc["accessors"][idx]
        view = doc["bufferViews"][a["bufferView"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        count = {"VEC3": 3, "VEC2": 2, "SCALAR": 1}[a["type"]]
        dtype = np.dtype({5123: "<u2", 5126: "<f4"}[a["componentType"]])
        return np.ndarray(
            (a["count"], count),
            dtype,
            data,
            start,
            (view.get("byteStride", count * dtype.itemsize), dtype.itemsize),
        )

    def z_up(idx):
        return accessor(idx)[:, [0, 2, 1]] * [1, -1, 1]

    parts = []
    for part in doc["meshes"][0]["primitives"]:
        if part.get("mode", 4) != 4:
            raise ValueError("Expected triangles")
        attrs = part["attributes"]
        pbr = doc["materials"][part["material"]]["pbrMetallicRoughness"]
        texture = uv = None
        if "baseColorTexture" in pbr:
            tex = doc["textures"][pbr["baseColorTexture"]["index"]]
            view = doc["bufferViews"][doc["images"][tex["source"]]["bufferView"]]
            off = view.get("byteOffset", 0)
            texture = data[off : off + view["byteLength"]]
            uv = accessor(attrs["TEXCOORD_0"]).copy()
            uv[:, 1] = 1 - uv[:, 1]  # glTF top left to OBJ bottom left
        parts.append(
            (
                doc["materials"][part["material"]]["name"],
                pbr,
                z_up(attrs["POSITION"]),
                z_up(attrs["NORMAL"]),
                uv,
                accessor(part["indices"]).reshape(-1, 3),
                texture,
            )
        )
    return doc["asset"]["copyright"], parts


def write_obj(path, name, xyz, normals, uv, faces):
    with path.open("w") as f:
        f.write(f"mtllib materials.mtl\no {name}\n")
        np.savetxt(f, xyz, fmt="v %.8g %.8g %.8g")
        np.savetxt(f, normals, fmt="vn %.7g %.7g %.7g")
        if uv is not None:
            np.savetxt(f, uv, fmt="vt %.7g %.7g")
        f.write(f"usemtl {name}\n")
        vertex = "{0}/{0}/{0}" if uv is not None else "{0}//{0}"
        for face in faces.astype(int) + 1:
            f.write("f " + " ".join(vertex.format(i) for i in face) + "\n")


def collision_hulls(parts, xyz):
    # V-HACD expects flat VTK triangles (3, i, j, k) with global vertex indices.
    faces = []
    offset = 0
    for part in parts:
        triangles = part[5].astype(np.uint32) + offset
        faces.append(np.column_stack((np.full(len(triangles), 3, np.uint32), triangles)))
        offset += len(part[2])
    hulls = vhacdx.compute_vhacd(
        xyz,
        np.concatenate(faces).ravel(),
        maxConvexHulls=6,
        resolution=120000,
        maxNumVerticesPerCH=32,
        asyncACD=False,
    )
    if not hulls:
        raise ValueError("Empty collision model")
    return [vertices for vertices, _ in hulls]


def convert(slug):
    credit, parts = load(ASSETS / "source" / (slug + ".glb"))
    directory = ASSETS / "plush" / slug
    directory.mkdir(exist_ok=True, parents=True)
    coords = np.concatenate([p[2] for p in parts])
    center = (coords.min(0) + coords.max(0)) / 2
    extent = np.ptp(coords, axis=0)
    xml = ET.Element("asset")
    mtl = []
    for label, pbr, xyz, normals, uv, faces, texture in parts:
        key = f"{slug}_{label}"
        write_obj(directory / f"{label}.obj", key, xyz - center, normals, uv, faces)
        rgba = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1]), float)
        # glTF factors are linear. MuJoCo's classic renderer uses display colors.
        rgb = rgba[:3]
        rgb[:] = np.where(rgb < 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
        mtl += [f"newmtl {key}", "Kd " + values(rgb)]
        material = {
            "name": key,
            "rgba": values(rgba),
            "shininess": "0.32",
            "specular": str(0.35 if pbr.get("roughnessFactor", 1) < 0.4 else 0.035),
        }
        if texture is not None:
            filename = f"{label}.png"
            Image.open(io.BytesIO(texture)).convert("RGB").save(directory / filename)
            ET.SubElement(xml, "texture", name=key, type="2d", file=filename)
            material["texture"] = key
            mtl.append("map_Kd " + filename)
        ET.SubElement(xml, "material", **material)
        ET.SubElement(xml, "mesh", name=key, file=f"{label}.obj", inertia="shell")
        mtl.append("")
    for i, hull in enumerate(collision_hulls(parts, coords - center)):
        ET.SubElement(xml, "mesh", name=f"{slug}_hull_{i}", vertex=values(hull.ravel()))
    ET.indent(xml)
    ET.ElementTree(xml).write(directory / "materials.xml", encoding="unicode")
    (directory / "materials.mtl").write_text("\n".join(mtl))
    print(slug, len(parts), np.round(extent * 1000, 1))
    return {"credit": credit, "extent_m": extent.tolist(), "triangles": sum(len(p[5]) for p in parts)}


if __name__ == "__main__":
    inventory = {slug: convert(slug) for slug in NAMES}
    (ASSETS / "plush" / "catalog.json").write_text(json.dumps(inventory, indent=2) + "\n")
