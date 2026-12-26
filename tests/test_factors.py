"""Tests for the scene factors (atlas/factors.py).

Light: numpy, scipy and pytest only. The functions that call MuJoCo run twice: on a real MjModel compiled
from a tiny MJCF scene (skipped when mujoco is not installed) and on plain numpy arrays behind a stand-in
`mujoco` module whose quaternion maths comes from scipy. Nothing is simulated.
"""
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from atlas import factors as F  # noqa: E402
from atlas.factors import BACKGROUND, CAMERA, COLOUR, COLOURS, FACTORS, LIGHTING, WORDED  # noqa: E402

# LIBERO-Spatial task 0, as recorded in results/*/episodes.jsonl.
STOCK = "pick up the black bowl between the plate and the ramekin and place it on the plate"

# --- a small scene: the agentview camera at its LIBERO pose, two lights, the target bowl and its look-alikes ---
STOCK_POS = np.array([0.6586, 0.0, 1.6104])  # results/camera1-5x20x2, factor_info.pos_stock
STOCK_QUAT = np.array([0.638, 0.3048, 0.3048, 0.638])
STOCK_QUAT = STOCK_QUAT / np.linalg.norm(STOCK_QUAT)
WRIST_POS = np.array([0.05, 0.0, 0.0])
WRIST_QUAT = np.array([0.0, 0.70710678, 0.70710678, 0.0])
AGENT, WRIST = 0, 1  # camera ids when agentview is fixed to the world

MATS = [  # name, textured, rgba (asset order = material id)
    ("bowl1_body", True, (1.0, 1.0, 1.0, 1.0)),   # the target's textured material (LIBERO: rgba 1, texture)
    ("bowl1_trim", False, (0.5, 0.5, 0.5, 0.7)),  # a second material on another body of the target
    ("bowl2_body", True, (1.0, 1.0, 1.0, 1.0)),   # the other black bowl: must stay stock
    ("bowl10_body", False, (0.3, 0.3, 0.3, 1.0)),  # "akita_black_bowl_10_*" shares the target's name prefix
    ("table", True, (0.9, 0.9, 0.9, 1.0)),
]
TARGET_MATS, OTHER_MATS = [0, 1], [2, 3, 4]
BODIES = ["akita_black_bowl_1_main", "akita_black_bowl_1_handle", "akita_black_bowl_2_main",
          "akita_black_bowl_10_main", "robot0_link"]
GEOMS = {  # body -> material of each of its geoms (None: no material)
    "world": ["table"],
    "akita_black_bowl_1_main": ["bowl1_body", None, "bowl1_body"],
    "akita_black_bowl_1_handle": ["bowl1_trim"],
    "akita_black_bowl_2_main": ["bowl2_body"],
    "akita_black_bowl_10_main": ["bowl10_body"],
    "robot0_link": [None],
}
LIGHT = {"diffuse": 0.8, "ambient": 0.05, "specular": 0.3}
HEADLIGHT = {"diffuse": 0.4, "ambient": 0.1, "specular": 0.5}
MAT_ID = {name: i for i, (name, _, _) in enumerate(MATS)}


def _s(v) -> str:
    return " ".join(repr(float(x)) for x in v)


def _mjcf(agentview_body: str | None) -> str:
    cam = f'<camera name="agentview" pos="{_s(STOCK_POS)}" quat="{_s(STOCK_QUAT)}"/>'
    geom = lambda mat: '<geom type="sphere" size="0.02"' + (f' material="{mat}"' if mat else "") + "/>"  # noqa: E731
    x = ["<mujoco>", "<visual><headlight " + " ".join(f'{k}="{v} {v} {v}"' for k, v in HEADLIGHT.items())
         + "/></visual>", "<asset>",
         '<texture name="tex" type="2d" builtin="checker" width="8" height="8" rgb1="0 0 0" rgb2="1 1 1"/>']
    x += [f'<material name="{n}" rgba="{_s(rgba)}"' + (' texture="tex"' if tex else "") + "/>" for n, tex, rgba in MATS]
    x += ["</asset>", "<worldbody>"]
    x += [f'<light name="l{i}" pos="{i} 0 3" dir="0 0 -1" ' + " ".join(f'{k}="{v} {v} {v}"' for k, v in LIGHT.items())
          + "/>" for i in range(2)]
    if agentview_body == "world":
        x.append(cam)
    x += [geom(m) for m in GEOMS["world"]]
    for b in BODIES:
        x.append(f'<body name="{b}" pos="0 0 0.9">')
        x += [geom(m) for m in GEOMS[b]]
        if b == "robot0_link":
            x.append(f'<camera name="robot0_eye_in_hand" pos="{_s(WRIST_POS)}" quat="{_s(WRIST_QUAT)}"/>')
        if agentview_body == b:
            x.append(cam)
        x.append("</body>")
    return "\n".join(x + ["</worldbody>", "</mujoco>"])


# --- the stand-in `mujoco` (only what factors.py calls), on plain arrays --------------------------------------
BODY, CAM = 1, 7


def _mj_shim() -> types.ModuleType:
    mj = types.ModuleType("mujoco")
    mj.mjtObj = SimpleNamespace(mjOBJ_BODY=BODY, mjOBJ_CAMERA=CAM)

    def name2id(m, kind, name):
        return m.names[kind].index(name) if name in m.names[kind] else -1

    def id2name(m, kind, i):
        return m.names[kind][i] if 0 <= i < len(m.names[kind]) else None

    def quat2mat(res, q):
        res[:] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix().ravel()

    def mulquat(res, a, b):  # Hamilton product, w first (MuJoCo's convention)
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        res[:] = [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                  w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]

    mj.mj_name2id, mj.mj_id2name, mj.mju_quat2Mat, mj.mju_mulQuat = name2id, id2name, quat2mat, mulquat
    return mj


def _arrays(agentview_body: str | None):
    bodies = ["world"] + BODIES
    cameras = [] if agentview_body is None else [("agentview", agentview_body, STOCK_POS, STOCK_QUAT)]
    cameras.append(("robot0_eye_in_hand", "robot0_link", WRIST_POS, WRIST_QUAT / np.linalg.norm(WRIST_QUAT)))
    cams, cam_body, cam_pos, cam_quat = zip(*cameras)
    cam_body = [bodies.index(b) for b in cam_body]
    geoms = [(bodies.index(b), -1 if m is None else MAT_ID[m]) for b in bodies for m in GEOMS[b]]
    texid = np.full((len(MATS), 10), -1, np.int32)
    texid[[i for i, (_, tex, _) in enumerate(MATS) if tex], 1] = 0
    light = {f"light_{k}": np.full((2, 3), v, np.float32) for k, v in LIGHT.items()}
    m = SimpleNamespace(
        names={BODY: bodies, CAM: cams}, nbody=len(bodies), ngeom=len(geoms), nlight=2,
        geom_bodyid=np.array([g[0] for g in geoms]), geom_matid=np.array([g[1] for g in geoms]),
        mat_rgba=np.array([rgba for _, _, rgba in MATS], np.float32), mat_texid=texid,
        cam_bodyid=np.array(cam_body), cam_pos=np.array(cam_pos, float), cam_quat=np.array(cam_quat, float),
        vis=SimpleNamespace(headlight=SimpleNamespace(**{k: np.full(3, v, np.float32) for k, v in HEADLIGHT.items()})),
        **light)
    d = SimpleNamespace(cam_xpos=np.zeros((len(cams), 3)), cam_xmat=np.zeros((len(cams), 9)))
    return m, d


@dataclass
class Scene:
    env: object  # what factors.apply_* take: robosuite's env, with sim.model / sim.data wrappers
    m: object
    d: object
    backend: str

    def state(self) -> dict[str, np.ndarray]:
        h = self.m.vis.headlight
        return {k: np.array(v, copy=True) for k, v in {
            "cam_pos": self.m.cam_pos, "cam_quat": self.m.cam_quat, "mat_rgba": self.m.mat_rgba,
            "mat_texid": self.m.mat_texid, "light_diffuse": self.m.light_diffuse,
            "light_ambient": self.m.light_ambient, "light_specular": self.m.light_specular,
            "headlight_diffuse": h.diffuse, "headlight_ambient": h.ambient, "headlight_specular": h.specular,
        }.items()}


@pytest.fixture(params=["mujoco", "shim"])
def build(request, monkeypatch):
    """build(agentview_body="world") -> Scene, on a real MjModel or on the stand-in."""
    if request.param == "mujoco":
        mujoco = pytest.importorskip("mujoco")
    else:
        monkeypatch.setitem(sys.modules, "mujoco", _mj_shim())

    def make(agentview_body: str | None = "world") -> Scene:
        if request.param == "mujoco":
            m = mujoco.MjModel.from_xml_string(_mjcf(agentview_body))
            d = mujoco.MjData(m)
        else:
            m, d = _arrays(agentview_body)
        env = SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(_model=m), data=SimpleNamespace(_data=d)))
        return Scene(env, m, d, request.param)

    return make


@pytest.fixture
def scene(build) -> Scene:
    return build()


def _rot(quat_wxyz) -> np.ndarray:
    q = np.asarray(quat_wxyz, float)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _look_at_table(pos, quat) -> np.ndarray:
    """Where the camera's optical axis (its -z) meets the table plane."""
    forward = -_rot(quat)[:, 2]
    return pos + (F.TABLE_Z - pos[2]) / forward[2] * forward


def _same_rotation(q1, q2, atol=1e-9) -> bool:
    return abs(abs(float(np.dot(q1, q2)) / np.linalg.norm(q1) / np.linalg.norm(q2)) - 1) < atol


# ============================================ factor definitions ============================================
def test_every_factor_is_registered_under_its_name_with_its_stock_among_its_levels():
    assert set(FACTORS) == {"lighting", "background", "colour", "camera"}
    for name, f in FACTORS.items():
        assert f.name == name
        assert f.stock in f.levels
        assert len(set(f.levels)) == len(f.levels), f"{name}: repeated level"
        labels = [f.label(lv) for lv in f.levels]
        assert len(set(labels)) == len(labels), f"{name}: two levels share a chart label: {labels}"


def test_colour_levels_are_stock_four_colours_and_the_same_four_worded():
    assert set(COLOUR.levels) == {COLOUR.stock} | set(COLOURS) | {c + WORDED for c in COLOURS}
    assert COLOUR.stock not in COLOURS
    assert max(COLOURS) < WORDED  # otherwise a plain colour would be read as the wording arm
    for c, (name, rgb) in COLOURS.items():
        assert COLOUR.label(c) == name
        assert COLOUR.label(c + WORDED) == f"{name}, said"
        assert all(0.0 <= x <= 1.0 for x in rgb) and len(rgb) == 3
    assert len({rgb for _, rgb in COLOURS.values()}) == len(COLOURS)
    assert len({name for name, _ in COLOURS.values()}) == len(COLOURS)


def test_every_non_stock_background_level_names_a_room():
    # A level without a room would run the stock scene while being recorded as the scanned room.
    assert BACKGROUND.stock not in F.ROOMS
    assert all(lv in F.ROOMS for lv in BACKGROUND.levels if lv != BACKGROUND.stock)


def test_lighting_levels_are_positive_scales():
    assert all(lv > 0 for lv in LIGHTING.levels)


@pytest.mark.parametrize("factor, level, label", [
    (LIGHTING, 0.15, "0.15x"),
    (LIGHTING, 1.0, "1x"),
    (LIGHTING, 1.6, "1.6x"),
    (CAMERA, -30.0, "-30°"),
    (CAMERA, 5, "5°"),
    (COLOUR, 0.0, "black"),
    (COLOUR, 12, "green, said"),  # an int level (from a CLI or JSON) finds its float key
    (COLOUR, 7.0, "7"),           # an unlabelled level falls back to the number
    (BACKGROUND, 1.0, "scanned room"),
    (BACKGROUND, 0.0, "stock"),
])
def test_label(factor, level, label):
    assert factor.label(level) == label


# ================================================ instruction ================================================
@pytest.mark.parametrize("level, colour", [(11.0, "red"), (12.0, "green"), (13.0, "blue"), (14.0, "yellow")])
def test_wording_arm_names_the_colour(level, colour):
    # As recorded in results/colour2-9x20x3: only "black" changes.
    assert F.instruction("colour", level, STOCK) == (
        f"pick up the {colour} bowl between the plate and the ramekin and place it on the plate")


@pytest.mark.parametrize("factor, level", [(f.name, lv) for f in FACTORS.values() for lv in f.levels
                                           if not (f is COLOUR and lv >= WORDED)] + [(None, None), ("colour", None)])
def test_instruction_is_stock_outside_the_wording_arm(factor, level):
    # Includes the camera's 20 and 30 degrees, which are numerically above WORDED.
    assert F.instruction(factor, level, STOCK) == STOCK


@pytest.mark.parametrize("stock", ["pick up the bowl and place it on the plate",
                                   "pick up the black bowl next to the black bowl"])
def test_wording_arm_refuses_an_instruction_without_exactly_one_black_bowl(stock):
    with pytest.raises(ValueError, match="black bowl"):
        F.instruction("colour", 11.0, stock)
    assert F.instruction("colour", 1.0, stock) == stock  # the unworded arm never edits it


# ================================================== lighting ==================================================
@pytest.mark.parametrize("scale", LIGHTING.levels)
def test_lighting_scales_every_light_component_and_the_headlight(scene, scale):
    before = scene.state()
    info = F.apply(scene.env, "lighting", scale)
    after = scene.state()
    for k in ("light_diffuse", "light_ambient", "light_specular",
              "headlight_diffuse", "headlight_ambient", "headlight_specular"):
        np.testing.assert_allclose(after[k], before[k] * scale, rtol=1e-6, err_msg=k)
    for k in ("cam_pos", "cam_quat", "mat_rgba", "mat_texid"):  # purely the lights
        np.testing.assert_array_equal(after[k], before[k])
    assert info["lights"] == 2
    np.testing.assert_allclose(info["light_diffuse_stock"], before["light_diffuse"], atol=1e-4)
    np.testing.assert_allclose(info["headlight_diffuse_stock"], before["headlight_diffuse"], atol=1e-4)
    json.dumps(info)  # written to episodes.jsonl


def test_lighting_accepts_an_unwrapped_model():
    m, d = _arrays("world")
    F.apply_lighting(SimpleNamespace(sim=SimpleNamespace(model=m, data=d)), 0.5)
    np.testing.assert_allclose(m.light_diffuse, 0.4)


# =================================================== colour ===================================================
@pytest.mark.parametrize("level", [lv for lv in COLOUR.levels if lv != COLOUR.stock])
def test_colour_recolours_only_the_target_bowl(scene, level):
    before = scene.state()
    assert (before["mat_texid"][TARGET_MATS[0]] >= 0).any()  # the target starts textured
    info = F.apply(scene.env, "colour", level)
    after = scene.state()
    name, rgb = COLOURS[level - WORDED if level >= WORDED else level]
    for i in TARGET_MATS:
        np.testing.assert_allclose(after["mat_rgba"][i, :3], rgb, rtol=1e-6)
        assert after["mat_rgba"][i, 3] == before["mat_rgba"][i, 3]  # alpha kept
        assert (after["mat_texid"][i] == -1).all()  # texture dropped, or it darkens the colour
    for i in OTHER_MATS:  # the other black bowl, akita_black_bowl_10 and the table
        np.testing.assert_array_equal(after["mat_rgba"][i], before["mat_rgba"][i])
        np.testing.assert_array_equal(after["mat_texid"][i], before["mat_texid"][i])
    assert info["target"] == F.COLOUR_TARGET
    assert info["materials"] == TARGET_MATS
    np.testing.assert_allclose(info["mat_rgba_stock"], before["mat_rgba"][TARGET_MATS], atol=1e-4)
    assert info["colour"] == name and info["rgb"] == list(rgb)
    json.dumps(info)


def test_worded_level_renders_exactly_like_its_unworded_colour(build):
    a, b = build(), build()
    F.apply_colour(a.env, 2.0)
    F.apply_colour(b.env, 12.0)
    for k, v in a.state().items():
        np.testing.assert_array_equal(v, b.state()[k], err_msg=k)


@pytest.mark.parametrize("level", [5.0, 0.5, -1.0, WORDED + 5])
def test_unknown_colour_level_raises_before_changing_anything(scene, level):
    before = scene.state()
    with pytest.raises(KeyError):
        F.apply_colour(scene.env, level)
    for k, v in scene.state().items():
        np.testing.assert_array_equal(v, before[k], err_msg=k)


@pytest.mark.parametrize("target", ["akita_black_bowl_3", "robot0"])  # absent; present but no material
def test_colour_refuses_a_target_without_materials(scene, target):
    with pytest.raises(RuntimeError, match=target):
        F.apply_colour(scene.env, 1.0, target=target)


def test_colour_target_prefix_does_not_reach_past_the_object_name(scene):
    info = F.apply_colour(scene.env, 3.0, target="akita_black_bowl_10")
    assert info["materials"] == [MAT_ID["bowl10_body"]]


# =================================================== camera ===================================================
# results/camera1-5x20x2/episodes.jsonl factor_info, from LIBERO's own agentview (rounded to 4 decimals there).
RECORDED_CAMERA = {
    5.0: ([0.6553, 0.0767, 1.6104], [0.6096, 0.2913, 0.3179, 0.6652]),
    10.0: ([0.6452, 0.1527, 1.6104], [0.58, 0.2771, 0.3303, 0.6912]),
    20.0: ([0.6056, 0.3009, 1.6104], [0.5175, 0.2473, 0.3532, 0.7391]),
    30.0: ([0.5408, 0.4398, 1.6104], [0.4511, 0.2156, 0.3734, 0.7814]),
}


@pytest.mark.parametrize("degrees", sorted(RECORDED_CAMERA))
def test_camera_reproduces_the_recorded_poses(scene, degrees):
    info = F.apply(scene.env, "camera", degrees)
    pos, quat = RECORDED_CAMERA[degrees]
    np.testing.assert_allclose(scene.m.cam_pos[AGENT], pos, atol=5e-4)
    np.testing.assert_allclose(scene.m.cam_quat[AGENT], quat, atol=5e-4)
    np.testing.assert_allclose(info["target"], [-0.221, 0.0, 0.9], atol=5e-4)
    np.testing.assert_allclose(info["pos_stock"], STOCK_POS, atol=1e-4)
    np.testing.assert_allclose(info["quat_stock"], STOCK_QUAT, atol=1e-4)
    np.testing.assert_allclose(info["pos"], pos, atol=5e-4)
    assert info["camera"] == F.CAMERA_NAME and info["degrees"] == degrees
    json.dumps(info)


@pytest.mark.parametrize("degrees", CAMERA.levels)
def test_camera_orbits_about_the_vertical_through_its_look_at_point(scene, degrees):
    pos0, quat0 = scene.m.cam_pos[AGENT].copy(), scene.m.cam_quat[AGENT].copy()
    target = _look_at_table(pos0, quat0)
    F.apply_camera(scene.env, degrees)
    pos, quat = scene.m.cam_pos[AGENT].copy(), scene.m.cam_quat[AGENT].copy()
    rz = Rotation.from_euler("z", degrees, degrees=True).as_matrix()

    assert pos[2] == pytest.approx(pos0[2], abs=1e-12)  # height kept
    assert np.linalg.norm(pos - target) == pytest.approx(np.linalg.norm(pos0 - target), abs=1e-12)  # distance
    az0 = np.arctan2(*(pos0 - target)[1::-1])
    az = np.arctan2(*(pos - target)[1::-1])
    assert np.rad2deg(np.angle(np.exp(1j * (az - az0)))) == pytest.approx(degrees, abs=1e-9)  # counter-clockwise
    np.testing.assert_allclose(_rot(quat), rz @ _rot(quat0), atol=1e-12)  # same tilt, no roll added
    np.testing.assert_allclose(_look_at_table(pos, quat), target, atol=1e-12)  # still looks at the same point
    assert np.linalg.norm(quat) == pytest.approx(1.0, abs=1e-12)
    # The wrist camera is not the factor.
    np.testing.assert_array_equal(scene.m.cam_pos[WRIST], WRIST_POS)


def test_camera_stock_level_is_the_stock_view(scene):
    F.apply_camera(scene.env, CAMERA.stock)
    np.testing.assert_allclose(scene.m.cam_pos[AGENT], STOCK_POS, atol=1e-12)
    np.testing.assert_allclose(scene.m.cam_quat[AGENT], STOCK_QUAT, atol=1e-12)


def test_camera_orbits_compose(build):
    a, b, c = build(), build(), build()
    F.apply_camera(a.env, 10.0)
    F.apply_camera(a.env, 20.0)
    F.apply_camera(b.env, 30.0)
    np.testing.assert_allclose(a.m.cam_pos[AGENT], b.m.cam_pos[AGENT], atol=1e-12)
    assert _same_rotation(a.m.cam_quat[AGENT], b.m.cam_quat[AGENT])
    F.apply_camera(c.env, -20.0)
    F.apply_camera(c.env, 20.0)  # there and back
    np.testing.assert_allclose(c.m.cam_pos[AGENT], STOCK_POS, atol=1e-12)
    assert _same_rotation(c.m.cam_quat[AGENT], STOCK_QUAT)


@pytest.mark.parametrize("degrees", [0.0, -30.0, 20.0])
def test_camera_sets_the_rendered_pose_for_the_first_frame(scene, degrees):
    F.apply_camera(scene.env, degrees)
    np.testing.assert_allclose(scene.d.cam_xpos[AGENT], scene.m.cam_pos[AGENT], atol=1e-12)
    np.testing.assert_allclose(scene.d.cam_xmat[AGENT].reshape(3, 3), _rot(scene.m.cam_quat[AGENT]), atol=1e-12)
    if scene.backend == "mujoco":  # and it is the pose MuJoCo itself computes from the model at the next step
        import mujoco

        xpos, xmat = scene.d.cam_xpos.copy(), scene.d.cam_xmat.copy()
        mujoco.mj_forward(scene.m, scene.d)
        np.testing.assert_allclose(scene.d.cam_xpos[AGENT], xpos[AGENT], atol=1e-9)
        np.testing.assert_allclose(scene.d.cam_xmat[AGENT], xmat[AGENT], atol=1e-9)


@pytest.mark.parametrize("agentview_body", [None, "robot0_link"])  # missing; riding on a moving body
def test_camera_refuses_an_agentview_that_is_not_fixed_to_the_world(build, agentview_body):
    s = build(agentview_body)
    before = s.state()
    with pytest.raises(RuntimeError, match="agentview"):
        F.apply_camera(s.env, 10.0)
    np.testing.assert_array_equal(s.state()["cam_pos"], before["cam_pos"])


# ================================================== dispatch ==================================================
@pytest.mark.parametrize("name", sorted(FACTORS))
def test_the_stock_level_of_every_factor_is_the_unmodified_task(scene, name):
    before = scene.state()
    info = F.apply(scene.env, name, FACTORS[name].stock)
    for k, v in scene.state().items():
        np.testing.assert_allclose(v, before[k], atol=1e-12, err_msg=k)
    assert F.instruction(name, FACTORS[name].stock, STOCK) == STOCK
    json.dumps(info)


def test_background_stock_records_no_room(scene):
    assert F.apply(scene.env, "background", BACKGROUND.stock) == {"room": None, "bodies": len(BODIES) + 1}


def test_background_room_records_its_placement_and_source(scene, tmp_path, monkeypatch):
    room = pytest.importorskip("atlas.room")  # PIL + scipy
    name = F.ROOMS[1.0]
    placement = {"collision": "heightfield", "pos": [0.19, 0.23, 0.0], "yaw_deg": -90.0}
    (tmp_path / name).mkdir()
    (tmp_path / name / "room.json").write_text(json.dumps(
        {"placement": placement, "source": {"url": "https://example.org/scan", "licence": "CC-BY"}}))
    monkeypatch.setattr(room, "ROOMS_DIR", tmp_path)
    before = scene.state()
    info = F.apply(scene.env, "background", 1.0)
    assert info == {"room": name, "bodies": len(BODIES) + 1, "placement": placement,
                    "source": "https://example.org/scan"}
    for k, v in scene.state().items():  # the room is built into the model at load time, not here
        np.testing.assert_array_equal(v, before[k], err_msg=k)


def test_background_level_without_a_room_raises(scene):
    """Not a silent stock scene recorded as that level."""
    with pytest.raises(KeyError, match="2.0"):
        F.apply(scene.env, "background", 2.0)


def test_unknown_factor_raises(scene):
    with pytest.raises(KeyError, match="texture"):
        F.apply(scene.env, "texture", 1.0)
