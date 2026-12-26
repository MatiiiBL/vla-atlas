"""atlas/room.py on a synthetic phone scan: a 6 x 4 m room with one table, written as a GLB with a known yaw, floor
height and table position, so the alignment, the height map, the collision proxies and the texture coordinates can
be checked against the truth. Needs numpy, scipy and pillow; the height-field check also needs mujoco.

  PYTHONPATH=. python -m pytest tests/test_room.py -q
"""
import io
import json
import math
import struct
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from atlas import room

HALF_X, HALF_Y, WALL_H = 3.0, 2.0, 2.4  # the room, in its own axes (z up, floor at 0)
TABLE = dict(x=(0.8, 1.8), y=(0.5, 1.1), top=0.45)  # off centre in x and y: a mirrored map puts it elsewhere
YAW, FLOOR = 12.0, -1.3  # how the phone's frame sits: walls 12 degrees off its axes, floor 1.3 m below its origin


def sheet(origin, u, v, step=0.04):
    """A tessellated rectangle origin + s u + t v (0 <= s, t <= 1), its normal along u x v. Scans have small triangles."""
    origin, u, v = (np.asarray(a, float) for a in (origin, u, v))
    n, m = (max(1, math.ceil(np.linalg.norm(a) / step)) for a in (u, v))
    s, t = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, m + 1), indexing="ij")
    k = np.arange((n + 1) * (m + 1)).reshape(n + 1, m + 1)
    a, b, c, d = k[:-1, :-1].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel(), k[:-1, 1:].ravel()
    st = np.stack([s.ravel(), t.ravel()], 1)
    return origin + st[:, :1] * u + st[:, 1:] * v, st, np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def room_mesh():
    X, Y, H = HALF_X, HALF_Y, WALL_H
    (tx0, tx1), (ty0, ty1), top = TABLE["x"], TABLE["y"], TABLE["top"]
    parts = [sheet((-X, -Y, 0), (2 * X, 0, 0), (0, 2 * Y, 0)),  # floor, facing up
             sheet((-X, -Y, 0), (0, 2 * Y, 0), (0, 0, H)), sheet((X, -Y, 0), (0, 0, H), (0, 2 * Y, 0)),
             sheet((-X, -Y, 0), (0, 0, H), (2 * X, 0, 0)), sheet((-X, Y, 0), (2 * X, 0, 0), (0, 0, H)),
             sheet((tx0, ty0, top), (tx1 - tx0, 0, 0), (0, ty1 - ty0, 0))]
    pos, uv, faces, n = [], [], [], 0
    for p, st, f in parts:
        pos.append(p), uv.append(st), faces.append(f + n)
        n += len(p)
    return np.concatenate(pos), np.concatenate(uv), np.concatenate(faces)


def write_glb(path, pos_zup, uv, faces, uv_type="float"):
    """pos_zup turned by YAW, moved to FLOOR and written y-up, as a phone scanner exports it."""
    c, s = math.cos(math.radians(YAW)), math.sin(math.radians(YAW))
    p = pos_zup @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + [0.7, -0.4, FLOOR]
    p = (p @ room.Y_UP_TO_Z_UP).astype("<f4")  # z up -> y up
    uv_acc = {"float": dict(componentType=5126), "ushort": dict(componentType=5123, normalized=True),
              "ubyte": dict(componentType=5121, normalized=True)}[uv_type]
    uv_data = {"float": uv.astype("<f4"), "ushort": np.round(uv * 65535).astype("<u2"),
               "ubyte": np.round(uv * 255).astype("u1")}[uv_type]
    png = io.BytesIO()
    Image.new("RGB", (4, 4), (200, 100, 50)).save(png, "PNG")
    blobs = [p.tobytes(), uv_data.tobytes(), faces.astype("<u4").tobytes(), png.getvalue()]
    views, binary = [], b""
    for b in blobs:
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(b)})
        binary += b + b"\0" * (-len(b) % 4)
    gltf = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
            "accessors": [dict(bufferView=0, componentType=5126, count=len(p), type="VEC3"),
                          dict(bufferView=1, count=len(uv), type="VEC2") | uv_acc,
                          dict(bufferView=2, componentType=5125, count=faces.size, type="SCALAR")],
            "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
            "textures": [{"source": 0}], "images": [{"bufferView": 3, "mimeType": "image/png"}],
            "bufferViews": views, "buffers": [{"byteLength": len(binary)}]}
    head = json.dumps(gltf).encode()
    head += b" " * (-len(head) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + len(binary)) + struct.pack("<I4s", len(head), b"JSON")
                     + head + struct.pack("<I4s", len(binary), b"BIN\0") + binary)
    return path


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    d = tmp_path_factory.mktemp("rooms")
    pos, uv, faces = room_mesh()
    info = room.convert_scan(write_glb(d / "scan.glb", pos, uv, faces), "r", out_root=d)
    return SimpleNamespace(info=info, dir=d / "r", pos=pos, uv=uv, faces=faces)


def test_alignment_recovers_the_yaw_the_floor_and_the_walls(scan):
    al = scan.info["alignment"]
    assert al["wall_angle_deg"] == pytest.approx(YAW, abs=0.3) and al["floor_z"] == pytest.approx(FLOOR, abs=0.01)
    walls = scan.info["walls"]
    assert walls["seen"] == {"x": [True, True], "y": [True, True]}
    assert walls["x"] == pytest.approx([-HALF_X, HALF_X], abs=0.05)
    assert walls["y"] == pytest.approx([-HALF_Y, HALF_Y], abs=0.05)
    assert scan.info["bbox"]["max"][2] == pytest.approx(WALL_H, abs=0.01)


@pytest.mark.parametrize("yaw", [-44.0, -12.3, 0.0, 30.0, 44.9])
@pytest.mark.parametrize("noise", [0.0, 0.001])  # metres of jitter on 4 cm triangles
def test_wall_angle_is_unbiased_at_any_yaw(yaw, noise):
    pos, _, faces = room_mesh()
    pos = pos + np.random.default_rng(0).normal(0, noise, pos.shape) if noise else pos
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    got = room.align(pos @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T, faces)["wall_angle_deg"]
    assert abs((got - yaw + 45) % 90 - 45) <= 0.5  # a bin; walls repeat every 90 degrees


def test_the_table_becomes_one_box_where_it_stands(scan):
    (box,) = [b for b in scan.info["collision"]["boxes"] if b["name"].startswith("furniture")]
    for ax, key in ((0, "x"), (1, "y")):
        lo, hi = TABLE[key]
        assert box["center"][ax] == pytest.approx((lo + hi) / 2, abs=0.06)
        assert 2 * box["half"][ax] == pytest.approx(hi - lo, abs=0.12)  # up to one 5 cm cell more on each side
    assert box["center"][2] + box["half"][2] == pytest.approx(TABLE["top"], abs=0.01)


def test_texture_coordinates_are_flipped_for_obj(scan):
    vt = np.array([line.split()[1:] for line in (scan.dir / "room.obj").read_text().splitlines()
                   if line.startswith("vt ")], float)
    np.testing.assert_allclose(vt, np.stack([scan.uv[:, 0], 1 - scan.uv[:, 1]], 1), atol=1e-4)


@pytest.mark.parametrize("uv_type, tol", [("ushort", 1e-4), ("ubyte", 3e-3)])
def test_normalized_integer_texture_coordinates_are_read_as_0_to_1(tmp_path, uv_type, tol):
    """glTF 2.0 also stores TEXCOORD_0 as normalized unsigned bytes or shorts: 65535 means 1.0."""
    pos, uv, faces = room_mesh()
    got = room.read_glb(write_glb(tmp_path / "a.glb", pos, uv, faces, uv_type))["uv"]
    np.testing.assert_allclose(got, uv, atol=tol)


def test_the_height_field_stands_where_the_scan_does(scan):
    """MuJoCo reads a height field's rows from +y: written the other way round, the table's collision surface sits
    mirrored in y, and an object put on the table falls to the floor (README, "One pitfall")."""
    mujoco = pytest.importorskip("mujoco")
    root = ET.Element("mujoco")
    model = SimpleNamespace(asset=ET.SubElement(root, "asset"), worldbody=ET.SubElement(root, "worldbody"))
    room.add_room_to_model(model, scan.dir, {"pos": [0, 0, 0], "yaw_deg": 0}, collision="heightfield")
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.geom_rgba[:, 3] = 1  # the proxies are invisible, and mj_ray skips invisible geoms
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    def height(x, y):  # of the first collision surface (group 0) below z = 2
        hit = np.zeros(1, np.int32)
        dist = mujoco.mj_ray(m, d, np.array([x, y, 2.0]), np.array([0, 0, -1.0]),
                             np.array([1, 0, 0, 0, 0, 0], np.uint8), 1, -1, hit)
        return 2.0 - dist

    x, y = sum(TABLE["x"]) / 2, sum(TABLE["y"]) / 2
    assert height(x, y) == pytest.approx(TABLE["top"], abs=0.02)
    for mirrored in ((x, -y), (-x, y), (-x, -y)):
        assert height(*mirrored) == pytest.approx(0.0, abs=0.02)
