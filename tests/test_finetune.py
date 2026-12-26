"""Tests for the fine-tuning pipeline. Fast ones run anywhere in the venv:

  PYTHONPATH=. .venv/bin/python -m pytest tests -q

The simulator tests (build a LIBERO env, ~10 s) run only with ATLAS_SIM_TESTS=1.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
torch = pytest.importorskip("torch")  # light CI installs no torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "finetune"))

from atlas.finetune import data as D  # noqa: E402
from atlas.finetune.demos import keep_mask  # noqa: E402
from atlas.finetune.jpeg import decode, encode  # noqa: E402
from atlas.finetune.train import ResumableOrder, TrainConfig, load_config, lr_at  # noqa: E402

sim = pytest.mark.skipif(os.environ.get("ATLAS_SIM_TESTS") != "1", reason="set ATLAS_SIM_TESTS=1")


# --- demos ------------------------------------------------------------------------------------------------
def test_keep_mask_drops_leading_and_repeated_noops():
    a = np.zeros((6, 7), np.float32)
    a[:, -1] = -1
    a[2, 0] = 0.5          # a real move
    a[4, -1] = 1           # gripper closes with no arm motion: kept
    a[5, -1] = 1           # still closed, no motion: dropped
    m = keep_mask(a)
    assert m.tolist() == [False, False, True, False, True, False]


# --- render (no simulator) ----------------------------------------------------------------------------------
def test_slot_angles_deterministic_and_stratified():
    pytest.importorskip("libero")
    try:
        from atlas.finetune.render import slot_angles
    except FileNotFoundError as e:  # LIBERO assets not downloaded
        pytest.skip(str(e))

    a = slot_angles(0, 3, 7, 3, 35.0)
    assert a[0] == 0 and len(a) == 4
    assert np.array_equal(a, slot_angles(0, 3, 7, 3, 35.0))
    assert not np.array_equal(a, slot_angles(0, 3, 8, 3, 35.0))
    edges = np.linspace(-35, 35, 4)
    for k in range(3):
        assert edges[k] <= a[1 + k] <= edges[k + 1]


def test_jpeg_roundtrip_close():
    y, x = np.mgrid[0:32, 0:32]
    img = np.stack([4 * x, 4 * y, 2 * (x + y)], -1).astype(np.uint8)  # smooth, like a render
    back = decode(encode(img))
    assert back.shape == img.shape and back.dtype == np.uint8
    assert np.abs(back.astype(int) - img).mean() < 3


# --- dataset ------------------------------------------------------------------------------------------------
def fake_renders(root: Path, demos=(0, 9), T=60, slots=3) -> Path:
    """A render.py-shaped folder: each frame is a flat colour that encodes (stream, t)."""
    task = root / "task0"
    task.mkdir(parents=True)
    for j in demos:
        blob, index = bytearray(), np.zeros((1 + 1 + slots, T, 2), np.int64)
        for s in range(2 + slots):
            for t in range(T):
                b = encode(np.full((16, 16, 3), 10 * s + t % 10, np.uint8))
                index[s, t] = (len(blob), len(b))
                blob.extend(b)
        (task / f"demo{j:03d}.bin").write_bytes(bytes(blob))
        np.savez(task / f"demo{j:03d}.npz", index=index, state=np.zeros((T, 8), np.float32) + j,
                 action=np.arange(T * 7, dtype=np.float32).reshape(T, 7),
                 angles=np.array([0.0, -20.0, 1.0, 25.0]), replay_success=True, task=0, language="pick it")
    return root


def test_dataset_split_chunk_and_padding(tmp_path):
    root = fake_renders(tmp_path)
    tr = D.RenderedDemos(root, "train", "stock")
    va = D.RenderedDemos(root, "val", "stock")
    assert [d["demo"] for d in tr.demos] == [0] and [d["demo"] for d in va.demos] == [9]
    item = tr[55]  # 5 steps before the end: 45 of the 50 chunk steps are padding
    assert item["action"].shape == (D.CHUNK, 7)
    assert item["action_is_pad"].sum() == 45 and not item["action_is_pad"][:5].any()
    assert torch.equal(item["action"][-1], item["action"][4])  # padded with the last action
    assert item["observation.images.image"].dtype == torch.uint8
    assert item["observation.images.image"].shape == (3, 16, 16)
    assert item["task"] == "pick it" and item["angle"] == 0.0


def test_modes_pick_the_right_view(tmp_path):
    root = fake_renders(tmp_path)
    stock = D.RenderedDemos(root, "train", "stock")
    render = D.RenderedDemos(root, "train", "render", p_stock=0.0)
    fixed = D.RenderedDemos(root, "train", "render", fixed_slot=3)
    image = D.RenderedDemos(root, "train", "image", p_stock=0.0)
    assert {stock[i]["angle"] for i in range(20)} == {0.0}
    assert 0.0 not in {render[i]["angle"] for i in range(40)}
    assert {fixed[i]["angle"] for i in range(10)} == {25.0}
    it = image[3]
    assert it["warped"] and it["angle"] == 0.0
    # the agentview image of slot k at step t is the flat colour 10 * (1 + k) + t % 10 (see fake_renders)
    v = stock[3]["observation.images.image"].float().mean().item()
    assert abs(v - (10 * 1 + 3)) < 2


@pytest.mark.parametrize("mode", ["render", "image"])
def test_augmentation_draws_follow_the_torch_seed(tmp_path, mode):
    """train.py seeds torch (and through it every DataLoader worker), so a rerun must pick the same views."""
    ds = D.RenderedDemos(fake_renders(tmp_path), "train", mode, p_stock=0.5)

    def draws(seed):
        torch.manual_seed(seed)
        return [(it["angle"], it["warped"]) for it in (ds[i] for i in range(40))]
    assert draws(0) == draws(0)
    assert draws(0) != draws(1)


def test_views_without_augmentation_leave_the_noise_stream_alone(tmp_path):
    root = fake_renders(tmp_path)
    for ds in (D.RenderedDemos(root, "train", "stock"), D.RenderedDemos(root, "val", "render", fixed_slot=2)):
        torch.manual_seed(0)
        before = torch.get_rng_state()
        ds[3]
        assert torch.equal(torch.get_rng_state(), before)


def test_workers_draw_different_views(tmp_path):
    from torch.utils.data import DataLoader

    ds = D.RenderedDemos(fake_renders(tmp_path), "train", "render", p_stock=0.0)

    def angles():
        torch.manual_seed(0)
        batches = [[0] * 16, [0] * 16]  # the same frame, once per worker
        return [b["angle"].tolist() for b in DataLoader(ds, batch_sampler=batches, num_workers=2)]
    a = angles()
    assert a[0] != a[1] and a == angles()


# --- training helpers ----------------------------------------------------------------------------------------
def test_lr_schedule():
    cfg = TrainConfig(steps=1000, warmup=100, lr=1e-4, min_lr=1e-5)
    assert lr_at(cfg, 0) == pytest.approx(1e-6)
    assert lr_at(cfg, 99) == pytest.approx(1e-4)
    assert lr_at(cfg, 1000) == pytest.approx(1e-5)
    assert all(lr_at(cfg, s) >= lr_at(cfg, s + 1) for s in range(100, 999))


def test_resumable_order_continues_exactly_across_epochs():
    o = ResumableOrder(n=37, seed=5)  # 37 % 4 = 1: every epoch drops one sample
    ref = [b for _, b in zip(range(40), o.batches(0, 4))]  # 4+ epochs
    for start in (0, 5, 9, 13, 27):
        again = [b for _, b in zip(range(40 - start), o.batches(start, 4))]
        assert again == ref[start:], start
    assert all(len(set(sum(ref[e * 9:(e + 1) * 9], []))) == 36 for e in range(4))  # no repeats in an epoch


def test_resume_mid_run_matches_uninterrupted():
    o = ResumableOrder(n=40, seed=1)  # 40 % 8 == 0: no dropped tail, so any batch boundary resumes exactly
    ref = list(zip(range(25), o.batches(0, 8)))
    again = list(zip(range(10), o.batches(15, 8)))
    assert [b for _, b in again] == [b for _, b in ref[15:25]]


def test_config_rejects_unknown_keys(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: x\nbatch_sise: 8\n")
    with pytest.raises(SystemExit):
        load_config(p, [])
    assert load_config(None, ["steps=5", "betas=[0.9, 0.99]"]).betas == (0.9, 0.99)


def test_shipped_configs_load():
    for p in sorted((REPO / "configs" / "finetune").glob("*.yaml")):
        cfg = load_config(p, [])
        assert cfg.mode in D.MODES, p


# --- analysis ----------------------------------------------------------------------------------------------
def write_arm(runs: Path, arm: str, rule) -> None:
    for half, inits in (("a", range(20, 30)), ("b", range(30, 40))):
        d = runs / f"camft-{arm}-{half}"
        d.mkdir(parents=True)
        rows = [{"init_state": i, "seed": 20000 + i, "level": lv, "success": bool(rule(i, lv)), "factor": "camera"}
                for i in inits for lv in (-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0)]
        (d / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_compare_policies_detects_a_fix_and_not_a_null(tmp_path):
    import compare_policies as C

    stock = lambda i, lv: abs(lv) < 15 or i % 4 == 0  # noqa: E731  fails at large angles on most layouts
    write_arm(tmp_path, "stock", stock)
    write_arm(tmp_path, "render", lambda i, lv: i % 5 != 0)  # robust: same rate at every angle
    write_arm(tmp_path, "same", stock)
    out = C.analyse(tmp_path, ["render", "same"])
    r = out["render"]["primary_rotated_pooled"]
    assert r["pairs"] == 120 and r["diff"] > 0 and r["p_perm_states"] < 0.05
    assert out["render"]["verdict_primary"].startswith("fine-tuned better")
    assert out["render"]["slope_difference"]["statistic"] > 0
    assert out["same"]["primary_rotated_pooled"]["p_perm_states"] == 1.0
    assert out["same"]["verdict_primary"] == "no significant difference at rotated views"


# --- simulator ---------------------------------------------------------------------------------------------
@sim
def test_set_camera_matches_the_atlas_factor_and_restores():
    import mujoco

    from atlas import factors
    from atlas.finetune.render import make_env, set_camera

    env = make_env(0)
    m = env.atlas_model()
    c = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, factors.CAMERA_NAME)
    stock = m.cam_pos[c].copy(), m.cam_quat[c].copy()
    set_camera(env, 20.0)
    set_camera(env, 20.0)  # idempotent: orbits from the stock pose, not from the last one
    moved = m.cam_pos[c].copy(), m.cam_quat[c].copy()
    set_camera(env, 0.0)
    assert np.allclose(m.cam_pos[c], stock[0]) and np.allclose(m.cam_quat[c], stock[1])
    m.cam_pos[c], m.cam_quat[c] = stock
    factors.apply_camera(env._env.env, 20.0)  # what the atlas eval does after reset
    assert np.allclose(m.cam_pos[c], moved[0]) and np.allclose(m.cam_quat[c], moved[1])
    env.close()


@sim
def test_rendered_stock_frame_equals_the_eval_observation():
    """Slot 0 of a demo's first state, rendered by render.py, is what LiberoEnv gives the policy in that state."""
    from lerobot.sim.integrations import libero as L

    from atlas.finetune.render import make_env, observe, set_camera

    env = make_env(0)
    state = env._env.sim.get_state().flatten()
    set_camera(env, 0.0)
    a = observe(env, state)
    raw = env._env.env._get_observations(force_update=True)
    b = L.canonical_observation(env._format_raw_obs(raw))
    for k in ("observation.images.image", "observation.images.image2", "observation.state"):
        assert np.array_equal(a[k], b[k]), k
    env.close()
