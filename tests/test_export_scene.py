"""atlas/export_scene.py on a small compiled model: what the browser replay draws must be what MuJoCo draws. Needs
mujoco and pillow only.

  PYTHONPATH=. python -m pytest tests/test_export_scene.py -q
"""
import json

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from atlas.export_scene import export_scene  # noqa: E402

WEDGE = 'vertex="0 0 0  .3 0 0  0 .2 0  0 0 .1" face="0 2 1  0 1 3  0 3 2  1 2 3" texcoord="0 0  1 0  0 1  .5 .5"'
XML = f"""<mujoco><asset>
  <texture name="checks" type="2d" builtin="checker" width="8" height="8" rgb1="1 0 0" rgb2="0 1 0"/>
  <texture name="blue" type="cube" builtin="flat" width="8" height="48" rgb1="0 0 1" rgb2="0 0 1"/>
  <material name="tiles" texture="checks" texrepeat="2 3" shininess=".25"/>
  <material name="paint" texture="blue"/>
  <mesh name="wedge" {WEDGE}/>
  <mesh name="wedge_copy" {WEDGE}/>
</asset><worldbody>
  <light pos="0 0 3" dir="0 0 -1" type="directional"/><light pos="1 0 3" diffuse=".5 .4 .3"/>
  <camera name="agentview" pos="1 0 1" fovy="50"/>
  <geom name="floor" type="plane" size="2 1 .1" group="1" material="tiles"/>
  <geom name="hidden" type="box" size=".1 .1 .1" group="1" rgba="1 0 0 0"/>
  <geom name="collision" type="box" size=".1 .1 .1" group="0"/>
  <body name="cup" pos="0 0 1"><freejoint/>
    <geom name="cap" type="capsule" size=".05 .1" pos=".1 0 0" group="1" material="paint"/>
    <geom name="w1" type="mesh" mesh="wedge" group="1" rgba="1 .5 0 1"/>
    <geom name="w2" type="mesh" mesh="wedge_copy" group="1"/>
  </body>
</worldbody></mujoco>"""


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp("scene")
    m = mujoco.MjModel.from_xml_string(XML)
    scene = export_scene(m, out, stock=True)
    assert json.loads((out / "scene.json").read_text()) == scene
    return m, scene, out


def test_only_what_a_camera_draws_is_exported(exported):
    _, s, _ = exported
    assert [(g["name"], g["type"], s["bodies"][g["body"]]["name"]) for g in s["geoms"]] == [
        ("floor", "plane", "world"), ("cap", "capsule", "cup"), ("w1", "mesh", "cup"), ("w2", "mesh", "cup")]
    cap = s["geoms"][1]
    assert cap["size"][:2] == [0.05, 0.1] and cap["pos"] == [0.1, 0.0, 0.0] and cap["quat"] == [1.0, 0.0, 0.0, 0.0]
    assert s["geoms"][2]["rgba"] == [1.0, 0.5, 0.0, 1.0] and s["geoms"][2]["material"] == -1
    assert s["stock"] is True and s["format"] == "vla-atlas-scene/1"


def test_materials_textures_lights_and_cameras(exported):
    m, s, out = exported
    tiles, paint = (s["materials"][str(s["geoms"][i]["material"])] for i in (0, 1))
    assert (tiles["texrepeat"], tiles["shininess"], tiles["mean_rgb"]) == ([2.0, 3.0], 0.25, [0.5, 0.5, 0.0])
    from PIL import Image

    png = np.asarray(Image.open(out / s["textures"][str(tiles["texture"])]["file"]).convert("RGB"))
    np.testing.assert_array_equal(png.reshape(-1), m.tex_data[m.tex_adr[0]: m.tex_adr[0] + 8 * 8 * 3])
    assert paint["texture"] is None and paint["mean_rgb"] == [0.0, 0.0, 1.0]  # a cube texture: its mean colour only
    assert [li["directional"] for li in s["lights"]] == [True, False] and s["lights"][1]["diffuse"] == [0.5, 0.4, 0.3]
    assert s["cameras"] == [{"name": "agentview", "body": 0, "pos": [1.0, 0.0, 1.0], "quat": [1.0, 0.0, 0.0, 0.0], "fovy": 50.0}]


def test_a_geoms_own_colour_wins_over_its_material_as_in_mujoco(tmp_path):
    """MuJoCo draws a geom in its own rgba, when it has one, even if it also has a material."""
    m = mujoco.MjModel.from_xml_string("""<mujoco><asset><material name="white" rgba="1 1 1 1"/><material name="clear" rgba="1 1 1 0"/>
      </asset><worldbody><light pos="0 0 3"/>
      <geom name="red" type="box" size=".1 .1 .1" group="1" material="white" rgba=".9 .1 .1 1"/>
      <geom name="white" type="box" size=".1 .1 .1" group="1" material="white"/>
      <geom name="hidden" type="box" size=".1 .1 .1" group="1" material="white" rgba="0 0 0 0"/>
      <geom name="hidden_material" type="box" size=".1 .1 .1" group="1" material="clear"/>
    </worldbody></mujoco>""")
    data = mujoco.MjData(m)
    mujoco.mj_forward(m, data)
    drawn = mujoco.MjvScene(m, maxgeom=20)
    mujoco.mjv_updateScene(m, data, mujoco.MjvOption(), None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_ALL, drawn)
    colour = {g.objid: g.rgba.round(4).tolist() for g in drawn.geoms[: drawn.ngeom] if g.objtype == mujoco.mjtObj.mjOBJ_GEOM}
    s = export_scene(m, tmp_path)
    assert [g["name"] for g in s["geoms"]] == ["red", "white"]
    red, white = s["geoms"]  # the viewer picks by the same rule (drawnColour in viewer/src/scene.js)
    assert red["rgba"] == pytest.approx(colour[0], abs=1e-4) and white["rgba"] == [0.5, 0.5, 0.5, 1.0]
    assert s["materials"][str(white["material"])]["rgba"] == pytest.approx(colour[1], abs=1e-4)


def test_meshes_round_trip_and_identical_ones_are_stored_once(exported):
    m, s, out = exported
    blob = (out / "meshes.bin").read_bytes()
    assert len(blob) == s["meshes_bytes"]
    a, b = (s["meshes"][str(s["geoms"][i]["mesh"])] for i in (2, 3))
    assert a["position"] == b["position"] and (a["name"], b["name"]) == ("wedge", "wedge_copy")

    def read(part, dtype, width):
        return np.frombuffer(blob, dtype, a[part]["length"], a[part]["offset"]).reshape(-1, width)
    index = read("index", "<u4", 1).ravel()
    assert index.max() < a["vertices"] and len(index) == a["count"] == 3 * m.mesh_facenum[0]
    np.testing.assert_array_equal(read("position", "<f4", 3)[index], m.mesh_vert[m.mesh_face[: m.mesh_facenum[0]]].reshape(-1, 3))
    np.testing.assert_array_equal(read("normal", "<f4", 3)[index],
                                  m.mesh_normal[m.mesh_facenormal[: m.mesh_facenum[0]]].reshape(-1, 3))
    np.testing.assert_array_equal(read("uv", "<f4", 2)[index],
                                  m.mesh_texcoord[m.mesh_facetexcoord[: m.mesh_facenum[0]]].reshape(-1, 2))
