"""scripts/summarize.py (per-level and per-cell aggregation of a sweep's episode records, the viewer export)
and scripts/compare_repeats.py (does a rerun replay the same actions?), on small synthetic runs written under
a temporary VLA_ATLAS_DATA (atlas.paths.DATA is monkeypatched; nothing touches the real data or results dirs;
Node and git are never run).

  PYTHONPATH=.:scripts python -m pytest tests/test_summarize.py -q
"""
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import binomtest

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import atlas.paths as P  # noqa: E402
import compare_repeats as CR  # noqa: E402
import summarize as S  # noqa: E402

LEVELS = [0.15, 0.6, 1.0, 1.6]  # 0.6 never ran (a sweep cut short)
INSTRUCTION = "pick up the black bowl between the plate and the ramekin and place it on the plate"


def header(levels=LEVELS, init_states=(0, 1), repeats=2, dirty_code=False):
    return {
        "config": {"run_id": "syn", "suite": "libero_spatial", "task_id": 0, "factor": "lighting",
                   "levels": list(levels), "init_states": list(init_states), "repeats": repeats, "seed_base": 1000,
                   "policy_path": "/data/models/smolvla_libero", "device": "mps"},
        "policy": {"type": "smolvla", "n_action_steps": 1},
        "machine": {"model": "Mac16,12", "chip": "Apple M4", "memory_gb": "16", "os": "macOS 27.2.1"},
        "versions": {"lerobot": "0.7.0", "torch": "2.15.0", "mujoco": "3.8.1", "robosuite": "1.4.0",
                     "hf-libero": "0.1.5"},
        "git": {"commit": "0123456789abcdef", "dirty": True, "dirty_code": dirty_code},
        "started": "2026-12-02T07:58:03-0500",
    }


def episode(level, init, repeat, success, n_steps, wall=60.0, pol=500.0, step=520.0):
    return {"episode_id": f"lighting-{level:g}_init{init:02d}_r{repeat}", "instruction": INSTRUCTION,
            "factor": "lighting", "level": level, "init_state": init, "repeat": repeat,
            "seed": 1000 + init + 1000 * repeat, "success": success, "success_step": n_steps if success else None,
            "n_steps": n_steps, "wall_s": wall, "policy_ms_median": pol, "step_ms_median": step}


# Stock (1.0): 3/4, successes after 100, 120, 90 steps. 0.15x: 2/4 (80, 60). 1.6x: 0/4. Written out of repeat
# order (a resumed run appends), with one episode lacking timings.
EPISODES = [
    episode(1.0, 0, 1, False, 280, wall=140.0),
    episode(0.15, 0, 1, True, 60),
    episode(1.6, 0, 1, False, 280),
    episode(1.0, 0, 0, True, 100, wall=50.0),
    episode(0.15, 0, 0, True, 80, pol=None, step=None),
    episode(1.6, 0, 0, False, 280),
    episode(1.0, 1, 0, True, 120),
    episode(0.15, 1, 0, False, 280),
    episode(1.6, 1, 0, False, 280),
    episode(1.0, 1, 1, True, 90),
    episode(0.15, 1, 1, False, 280),
    episode(1.6, 1, 1, False, 280),
]


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "DATA", tmp_path / "data")
    return tmp_path / "data"


def write_run(data: Path, run_id: str, head: dict, eps: list) -> Path:
    d = data / "runs" / run_id
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps(head))
    (d / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps) + "\n")  # trailing blank line
    return d


def wilson_ref(k, n):
    ci = binomtest(k, n).proportion_ci(method="wilson")
    return [round(ci.low, 4), round(ci.high, 4)]


# --- summarize ----------------------------------------------------------------------------------------------
def test_summarize_levels(data, tmp_path):
    write_run(data, "syn", header(), EPISODES)
    s = S.summarize("syn", tmp_path / "results")
    L = {x["level"]: x for x in s["levels"]}
    assert [x["level"] for x in s["levels"]] == LEVELS  # the config's order, including a level that never ran
    assert [x["label"] for x in s["levels"]] == ["0.15x", "0.6x", "1x", "1.6x"]
    assert [x["stock"] for x in s["levels"]] == [False, False, True, False]
    assert (L[1.0]["n"], L[1.0]["successes"], L[1.0]["rate"]) == (4, 3, 0.75)
    assert L[1.0]["ci95"] == wilson_ref(3, 4)
    assert L[1.0]["median_steps_success"] == 100.0  # median of 100, 120, 90: failures' 280 steps are excluded
    assert (L[0.15]["successes"], L[0.15]["median_steps_success"], L[0.15]["ci95"]) == (2, 70.0, wilson_ref(2, 4))
    assert (L[1.6]["rate"], L[1.6]["median_steps_success"], L[1.6]["ci95"]) == (0.0, None, wilson_ref(0, 4))
    assert (L[0.6]["n"], L[0.6]["rate"], L[0.6]["ci95"], L[0.6]["median_steps_success"]) == (0, None, [0.0, 1.0], None)


def test_summarize_paired_view_and_cells(data, tmp_path):
    write_run(data, "syn", header(), EPISODES)
    s = S.summarize("syn", tmp_path / "results")
    # each (initial state, level): the outcome of every seed in repeat order, whatever order the file is in
    assert s["paired"] == {"0": {"1.0": [True, False], "0.15": [True, True], "1.6": [False, False]},
                           "1": {"1.0": [True, True], "0.15": [False, False], "1.6": [False, False]}}
    cells = {(c["init_state"], c["level"]): c for c in s["cells"]}
    assert len(s["cells"]) == 2 * len(LEVELS)
    assert (cells[0, 1.0]["successes"], cells[0, 1.0]["n"], cells[0, 1.0]["rate"]) == (1, 2, 0.5)
    assert cells[0, 1.0]["ci95"] == wilson_ref(1, 2)
    assert (cells[1, 0.15]["rate"], cells[1, 0.15]["ci95"]) == (0.0, wilson_ref(0, 2))
    assert (cells[1, 0.6]["n"], cells[1, 0.6]["rate"], cells[1, 0.6]["ci95"]) == (0, None, [0.0, 1.0])
    # the cells partition the level totals
    for x in s["levels"]:
        assert sum(c["successes"] for c in s["cells"] if c["level"] == x["level"]) == x["successes"]
        assert sum(c["n"] for c in s["cells"] if c["level"] == x["level"]) == x["n"]


def test_summarize_timing_header_and_files(data, tmp_path):
    run = write_run(data, "syn", header(), EPISODES)
    s = S.summarize("syn", tmp_path / "results")
    walls = [e["wall_s"] for e in EPISODES]
    assert s["timing"]["episode_wall_s_median"] == round(float(np.median(walls)), 1)
    assert s["timing"]["total_wall_min"] == round(sum(walls) / 60, 1)
    assert s["timing"]["policy_call_ms_median_of_episode_medians"] == 500.0  # the missing timing is skipped
    assert s["n_episodes"] == 12 and s["instruction"] == INSTRUCTION and s["factor"] == "lighting"
    assert s["what"] == ("smolvla (smolvla_libero) on libero_spatial task 0, factor 'lighting', 2 stored initial "
                         "states x 4 levels x 2 repeat(s), simulated")
    assert s["axis_label"] == "lighting: scale on every light"
    assert s["git"]["commit"] == "0123456789abcdef" and s["config"]["levels"] == LEVELS
    out = tmp_path / "results" / "syn"
    assert json.loads((out / "summary.json").read_text()) == json.loads(json.dumps(s))
    assert (out / "episodes.jsonl").read_bytes() == (run / "episodes.jsonl").read_bytes()


def test_summarize_names_the_quantisation_arm(data, tmp_path):
    report = {"arm": "w8a8", "quantised_modules": 527}
    write_run(data, "q", header() | {"quant": "w8a8", "quantization": report}, EPISODES)
    s = S.summarize("q", tmp_path / "results")
    assert s["quant"] == "w8a8" and s["quantization"] == report and s["what"].endswith(", quantised: w8a8")
    write_run(data, "plain", header(), EPISODES)  # an fp32 run: no new keys, the same "what"
    s = S.summarize("plain", tmp_path / "results")
    assert "quant" not in s and "quantization" not in s and "quantised" not in s["what"]


def test_summarize_a_run_with_no_episodes_yet(data, tmp_path):
    write_run(data, "empty", header(), [])
    s = S.summarize("empty", tmp_path / "results")
    assert s["n_episodes"] == 0 and s["instruction"] is None and s["cells"] == [] and s["paired"] == {}
    assert all(x["n"] == 0 and x["rate"] is None and x["ci95"] == [0.0, 1.0] for x in s["levels"])
    assert s["timing"]["episode_wall_s_median"] is None and s["timing"]["total_wall_min"] == 0.0


def test_summarize_wilson_matches_scipy():
    for k, n in [(0, 4), (3, 4), (6, 10), (28, 40), (60, 60)]:
        ref = binomtest(k, n).proportion_ci(method="wilson")
        assert S.wilson(k, n) == pytest.approx((ref.low, ref.high), abs=1e-6)
    assert S.wilson(0, 0) == (0.0, 1.0)


@pytest.mark.parametrize("run_id", ["lighting2-5x4x8", "colour3-green-3x20x3"])
def test_committed_summary_reproduces(data, tmp_path, run_id):
    # The committed summary.json carries the run header; rebuild run.json from it and summarize the committed
    # episodes again.
    src = REPO / "results" / run_id
    if not (src / "summary.json").exists():
        pytest.skip(f"no committed results for {run_id}")
    ref = json.loads((src / "summary.json").read_text())
    d = data / "runs" / run_id
    d.mkdir(parents=True)
    shutil.copy(src / "episodes.jsonl", d)
    (d / "run.json").write_text(json.dumps({k: ref[k] for k in ("config", "policy", "machine", "versions", "git",
                                                                 "started")}))
    s = S.summarize(run_id, tmp_path / "results")
    assert json.loads(json.dumps(s)) == ref


# --- the scene the viewer gets ------------------------------------------------------------------------------
def scene(scale=1.0, stock_flag=None, order=1):
    s = {"format": "vla-atlas-scene/1",
         "lights": [{"name": "l0", "diffuse": [round(0.8 * scale, 4)] * 3, "ambient": [round(0.1 * scale, 4)] * 3},
                    {"name": "l1", "diffuse": [round(0.5 * scale, 4)] * 3, "ambient": [round(0.2 * scale, 4)] * 3}],
         "headlight": {"ambient": [round(0.1 * scale, 4)] * 3, "diffuse": [round(0.4 * scale, 4)] * 3},
         "meshes_bytes": 4}
    if stock_flag is not None:
        s["stock"] = stock_flag
    return dict(list(s.items())[::order])


def first_meta(level, factor="lighting"):
    # what apply_lighting records: the stock values read back from float32
    return {"factor": factor, "level": level,
            "factor_info": {"light_diffuse_stock": [[0.800000011920929] * 3, [0.5] * 3],
                            "headlight_diffuse_stock": [0.4000000059604645] * 3}}


def raw_scene(dirpath: Path, sc: dict, meshes=b"\x00\x01\x02\x03") -> Path:
    dirpath.mkdir(parents=True)
    (dirpath / "scene.json").write_text(json.dumps(sc))
    (dirpath / "meshes.bin").write_bytes(meshes)
    return dirpath


def test_stock_scene_undoes_the_lighting_scale_of_old_exports(tmp_path):
    # Old exports were written after the first episode had scaled every light by its level.
    stock = S.stock_scene_json(raw_scene(tmp_path / "a", scene(1.0)), first_meta(1.0))
    dimmed = S.stock_scene_json(raw_scene(tmp_path / "b", scene(0.5)), first_meta(0.5))
    bright = S.stock_scene_json(raw_scene(tmp_path / "c", scene(1.6, order=-1)), first_meta(1.6))
    assert stock == dimmed == bright  # one scene, one byte string, whichever run exported it
    got = json.loads(stock)
    assert got["stock"] is True
    assert got["lights"][0]["diffuse"] == [0.8] * 3 and got["lights"][1]["ambient"] == [0.2] * 3
    assert got["headlight"] == {"ambient": [0.1] * 3, "diffuse": [0.4] * 3}


def test_stock_scene_leaves_flagged_and_other_factor_exports_alone(tmp_path):
    flagged = scene(0.5, stock_flag=False)  # a new export says what it is: not undone
    assert json.loads(S.stock_scene_json(raw_scene(tmp_path / "a", flagged), first_meta(0.5))) == flagged
    cam = S.stock_scene_json(raw_scene(tmp_path / "b", scene(1.0)), first_meta(10.0, factor="camera"))
    assert json.loads(cam) == scene(1.0, stock_flag=True)


def fake_node(calls, returncode=0):
    def run(cmd, capture_output, text):
        calls.append(cmd)
        raw, out, frame = Path(cmd[2]), Path(cmd[3]), json.loads(Path(cmd[5]).read_text())
        calls.append(frame)
        if returncode == 0:
            out.mkdir(parents=True)
            shutil.copy(raw / "scene.json", out / "scene.json")
        return SimpleNamespace(returncode=returncode, stdout=json.dumps({"triangles": [100, 40], "meshes_bin": 2e6}),
                               stderr="node: boom")
    return run


def test_pack_scene_packs_each_distinct_scene_once(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(S.subprocess, "run", fake_node(calls))
    dest = tmp_path / "viewer"
    frame = np.array([[0.1234567, 1.0], [2.0, 3.0]])
    rel = S.pack_scene(raw_scene(tmp_path / "r1", scene(1.0)), first_meta(1.0), frame, dest)
    assert rel.startswith("scenes/") and len(rel) == len("scenes/") + 12
    assert calls[0][0] == "node" and calls[0][1].endswith("viewer/tools/pack-scene.mjs")
    assert calls[1] == {"poses": [[0.123457, 1.0], [2.0, 3.0]]}
    assert json.loads((dest / rel / "scene.json").read_text())["stock"] is True  # the packer got the stock scene
    # the same scene exported by a dimmed run: same hash, nothing packed again
    assert S.pack_scene(raw_scene(tmp_path / "r2", scene(0.5)), first_meta(0.5), frame, dest) == rel
    assert len(calls) == 2
    # a different mesh is a different scene
    other = S.pack_scene(raw_scene(tmp_path / "r3", scene(1.0), meshes=b"\x09"), first_meta(1.0), frame, dest)
    assert other != rel and len(calls) == 4


def test_pack_scene_failure_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setattr(S.subprocess, "run", fake_node([], returncode=1))
    with pytest.raises(RuntimeError, match="npm ci"):
        S.pack_scene(raw_scene(tmp_path / "r", scene()), first_meta(1.0), np.zeros((1, 7)), tmp_path / "v")


def add_episode_files(run: Path, eps: list, nbody=3):
    for k, e in enumerate(eps):
        d = run / "episodes" / e["episode_id"]
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps(e | {"factor_info": first_meta(e["level"])["factor_info"]}))
        np.save(d / "poses.npy", np.full((5, nbody, 7), k, dtype=np.float64) + np.arange(7) / 8)
        (d / "agentview.mp4").write_bytes(b"mp4" + bytes([k]))


@pytest.mark.parametrize("dirty_code,flag", [(False, False), (True, True), (None, True)])
def test_export_viewer(data, tmp_path, monkeypatch, dirty_code, flag):
    head = header(dirty_code=dirty_code)
    if dirty_code is None:  # run.json from before "dirty_code": falls back to "dirty"
        del head["git"]["dirty_code"]
    run = write_run(data, "syn", head, EPISODES)
    add_episode_files(run, EPISODES)
    seen = {}
    monkeypatch.setattr(S, "pack_scene", lambda raw, meta, frame, dest: seen.update(
        raw=raw, meta=meta, frame=frame) or "scenes/abc")
    dest = tmp_path / "viewer"
    stale = dest / "runs" / "syn" / "episodes" / "stale"
    stale.mkdir(parents=True)
    s = S.summarize("syn", tmp_path / "results")
    v = S.export_viewer(s, dest)
    assert not stale.exists()  # a re-export replaces the run's old files
    assert seen["raw"] == run / "scene" and seen["meta"]["episode_id"] == EPISODES[0]["episode_id"]
    assert seen["frame"].shape == (3, 7)  # every body's pose at step 0 of the first episode
    assert v["scene"] == "scenes/abc" and v["levels"] == s["levels"] and v["cells"] == s["cells"]
    assert [x["id"] for x in v["episodes"]] == [e["episode_id"] for e in EPISODES]
    assert v["episodes"][3] == {"level": 1.0, "init_state": 0, "success": True, "success_step": 100, "n_steps": 100,
                                "id": "lighting-1_init00_r0", "repeat": 0, "seed": 1000}
    for k, e in enumerate(EPISODES):
        ed = dest / "runs" / "syn" / "episodes" / e["episode_id"]
        meta = json.loads((ed / "meta.json").read_text())
        poses = np.frombuffer((ed / "poses.bin").read_bytes(), dtype="<f4").reshape(5, meta["nbody"], 7)
        assert meta["nbody"] == 3
        np.testing.assert_allclose(poses, np.full((5, 3, 7), k) + np.arange(7) / 8, rtol=1e-6)
        assert (ed / "agentview.mp4").read_bytes() == b"mp4" + bytes([k])
    assert "Commit 0123456" in v["provenance"] and "12 episodes, 0–4 per level" in v["provenance"]  # 0.6 never ran
    assert ("(uncommitted code changes)" in v["provenance"]) is flag
    assert "Apple M4" in v["provenance"] and "MuJoCo 3.8.1" in v["provenance"]


def test_export_viewer_names_the_policy_that_ran(data, tmp_path, monkeypatch):
    """Runs of a fine-tuned checkpoint (scripts/finetune/overnight.sh: .../runs/<arm>/policy) or on another device were
    exported as the stock checkpoint on MPS."""
    monkeypatch.setattr(S, "pack_scene", lambda *a: "scenes/abc")

    def export(run_id, **config):
        head = header()
        head["config"] |= config
        run = write_run(data, run_id, head, EPISODES)
        add_episode_files(run, EPISODES)
        s = S.summarize(run_id, tmp_path / "results")
        return s, S.export_viewer(s, tmp_path / "viewer")

    s, v = export("stock")
    assert v["policy_label"] == "SmolVLA (LIBERO fine-tune)"
    assert "SmolVLA, HuggingFaceVLA/smolvla_libero, on libero_spatial" in v["provenance"] and "on MPS" in v["provenance"]
    s, v = export("ft", policy_path="/data/finetune/runs/render/policy", device="cpu")
    assert s["what"].startswith("smolvla (fine-tuned: render) on libero_spatial")
    assert v["policy_label"] == "SmolVLA (fine-tuned: render)"
    assert "smolvla_libero" not in v["provenance"] and "fine-tuned: render" in v["provenance"]
    assert "MPS" not in v["provenance"] and "on CPU" in v["provenance"]
    head = header() | {"quant": "w4", "quantization": {"arm": "w4"}}
    add_episode_files(write_run(data, "q", head, EPISODES), EPISODES)
    v = S.export_viewer(S.summarize("q", tmp_path / "results"), tmp_path / "viewer")
    assert v["policy_label"] == "SmolVLA (LIBERO fine-tune, quantised: w4)" and "quantised: w4" in v["provenance"]


def test_export_viewer_refuses_episodes_that_do_not_fit_the_scene(data, tmp_path, monkeypatch):
    """A run has one exported scene, its first episode's. The scanned room adds a body, so with levels 0 and 1 of the
    background factor the viewer failed on the room's episodes and went on showing the previous one's result."""
    eps = [episode(1.0, i, 0, True, 4) for i in (0, 1)]
    run = write_run(data, "syn", header(), eps)
    add_episode_files(run, eps[:1], nbody=3)
    add_episode_files(run, eps[1:], nbody=4)
    raw_scene(run / "scene", scene(1.0, stock_flag=True) | {"bodies": [{}] * 3})
    monkeypatch.setattr(S, "pack_scene", lambda *a: "scenes/abc")
    earlier = tmp_path / "viewer" / "runs" / "syn" / "earlier_export"
    earlier.mkdir(parents=True)
    with pytest.raises(SystemExit, match="lighting-1_init01_r0 has 4 bodies"):
        S.export_viewer(S.summarize("syn", tmp_path / "results"), tmp_path / "viewer")
    assert [p.name for p in (tmp_path / "viewer" / "runs" / "syn").iterdir()] == ["earlier_export"]  # refused before writing

    # in a list of runs too: neither the good run's data nor the index is touched, and every summary is written
    good = write_run(data, "good", header(), eps)
    add_episode_files(good, eps)
    res, vd = tmp_path / "res", tmp_path / "viewer"
    monkeypatch.setattr(sys, "argv", ["summarize.py", "good", "syn", "--viewer", "--results-dir", str(res), "--viewer-dir", str(vd)])
    with pytest.raises(SystemExit, match="lighting-1_init01_r0 has 4 bodies"):
        S.main()
    assert [p.name for p in (vd / "runs").iterdir()] == ["syn"] and len(list(res.glob("*/summary.json"))) == 2


def test_a_resumed_run_names_the_commit_of_every_session(data, tmp_path, monkeypatch):
    """run.json's "git" is the first session's. After --resume on other code, publishing only that said the whole run came
    from a clean first commit."""
    head = header(dirty_code=False)
    clean, dirty = head["git"], {"commit": "beefbeefbeef", "dirty": True, "dirty_code": True, "changed": ["atlas/sweep.py"]}
    head["sessions"] = [{"started": "2026-12-02T07:58:03-0500", "skipped": 0, "git": clean},
                        {"started": "2026-12-03T07:58:03-0500", "skipped": 5, "git": dirty}]
    run = write_run(data, "syn", head, EPISODES)
    add_episode_files(run, EPISODES)
    monkeypatch.setattr(S, "pack_scene", lambda *a: "scenes/abc")
    s = S.summarize("syn", tmp_path / "results")
    first = {"started": "2026-12-02T07:58:03-0500", "commit": "0123456789abcdef", "dirty_code": False}
    second = {"started": "2026-12-03T07:58:03-0500", "commit": "beefbeefbeef", "dirty_code": True}
    assert s["sessions"] == [first | {"episodes": 5}, second | {"episodes": 7}]
    assert "Commits 0123456, beefbee (uncommitted code changes)." in S.export_viewer(s, tmp_path / "viewer")["provenance"]

    head["sessions"][1]["git"] = clean  # resumed on the same commit: one name
    (run / "run.json").write_text(json.dumps(head))
    s = S.summarize("syn", tmp_path / "results")
    assert "Commit 0123456." in S.export_viewer(s, tmp_path / "viewer")["provenance"]

    # a session that recorded nothing (stopped by the deadline, or crashed) produced none of the results
    head["sessions"] = [{"started": "a", "skipped": 0, "git": clean}, {"started": "b", "skipped": 12, "git": dirty}]
    (run / "run.json").write_text(json.dumps(head))
    s = S.summarize("syn", tmp_path / "results")
    assert "Commit 0123456." in S.export_viewer(s, tmp_path / "viewer")["provenance"]

    # a run.json from before sessions were recorded, resumed since: the first session is only in "git"
    head["sessions"] = [{"started": "b", "skipped": 4, "git": dirty}]
    (run / "run.json").write_text(json.dumps(head))
    s = S.summarize("syn", tmp_path / "results")
    assert [(x["commit"][:4], x["episodes"]) for x in s["sessions"]] == [("0123", 4), ("beef", 8)]

    # episodes lost between sessions are run again, so "skipped" can fall: no commit is dropped, no count is made up
    head["sessions"] = [{"started": str(k), "skipped": k, "git": clean | {"commit": c * 16}} for k, c in ((0, "a"), (5, "b"), (3, "c"))]
    (run / "run.json").write_text(json.dumps(head))
    s = S.summarize("syn", tmp_path / "results")
    assert [(x["commit"][0], x["episodes"]) for x in s["sessions"]] == [("a", None), ("b", None), ("c", None)]
    assert "Commits aaaaaaa, bbbbbbb, ccccccc." in S.export_viewer(s, tmp_path / "viewer")["provenance"]

    # --allow-dirty outside a git checkout
    del head["sessions"]
    (run / "run.json").write_text(json.dumps(head | {"git": clean | {"commit": ""}}))
    s = S.summarize("syn", tmp_path / "results")
    assert "Commit unknown." in S.export_viewer(s, tmp_path / "viewer")["provenance"]


def test_main_writes_summary_and_viewer_index(data, tmp_path, monkeypatch, capsys):
    run = write_run(data, "syn", header(), EPISODES)
    add_episode_files(run, EPISODES)
    monkeypatch.setattr(S, "pack_scene", lambda *a: "scenes/abc")
    res, vd = tmp_path / "results", tmp_path / "viewer"
    monkeypatch.setattr(sys, "argv", ["summarize.py", "syn", "--viewer", "--results-dir", str(res),
                                      "--viewer-dir", str(vd)])
    S.main()
    printed = json.loads(capsys.readouterr().out)
    assert printed["levels"] == [["0.15x", "2/4"], ["0.6x", "0/0"], ["1x", "3/4"], ["1.6x", "0/4"]]
    assert (res / "syn" / "summary.json").exists()
    index = json.loads((vd / "atlas.json").read_text())
    assert [r["run_id"] for r in index["runs"]] == ["syn"] and len(index["runs"][0]["episodes"]) == 12


# --- compare_repeats ----------------------------------------------------------------------------------------
def write_repeat_run(data: Path, run_id: str, eps: dict) -> None:
    """eps: {(init, level, seed): (success, actions)}"""
    run = data / "runs" / run_id
    lines = []
    for (i, lv, seed), (success, actions) in eps.items():
        eid = f"lighting-{lv:g}_init{i:02d}_s{seed}"
        (run / "episodes" / eid).mkdir(parents=True)
        (run / "episodes" / eid / "meta.json").write_text(json.dumps(
            {"success": success, "n_steps": len(actions), "actions": actions}))
        lines.append(json.dumps({"episode_id": eid, "init_state": i, "level": lv, "seed": seed}))
    (run / "episodes.jsonl").write_text("\n".join(lines))


def run_compare_repeats(tmp_path, monkeypatch, a_eps, b_eps):
    write_repeat_run(P.DATA, "A", a_eps)
    write_repeat_run(P.DATA, "B", b_eps)
    monkeypatch.setattr(CR, "REPO", tmp_path / "repo")  # main() writes REPO/results/B/repeatability.json
    monkeypatch.setattr(sys, "argv", ["compare_repeats.py", "A", "B"])
    CR.main()
    return json.loads((tmp_path / "repo" / "results" / "B" / "repeatability.json").read_text())


def test_compare_repeats(data, tmp_path, monkeypatch, capsys):
    base = [[0.2797, 0.4096, -0.0291], [0.1159, 0.0528, 0.2419], [0.5, -0.25, 0.0], [0.1, 0.1, 0.1]]
    drift = [row[:] for row in base]
    drift[2][1] += 0.01
    drift[3][0] -= 0.3
    a = {(0, 1.0, 1000): (True, base), (1, 1.0, 1001): (True, base), (2, 1.0, 1002): (False, base),
         (3, 1.0, 1003): (True, base)}
    b = {(0, 1.0, 1000): (True, [r[:] for r in base]),  # replays exactly
         (1, 1.0, 1001): (False, drift),  # drifts from step 2, outcome flips
         (2, 1.0, 1002): (False, base[:3]),  # same actions, but ends a step earlier
         (5, 1.0, 1005): (True, base)}  # nothing to compare with in A
    rep = run_compare_repeats(tmp_path, monkeypatch, a, b)
    assert rep["runs"] == ["A", "B"] and rep["pairs"] == 3
    assert rep["same_outcome"] == 2 and rep["identical_action_sequences"] == 1
    rows = {r["init_state"]: r for r in rep["rows"]}
    assert set(rows) == {0, 1, 2}
    assert rows[0]["identical_actions"] and rows[0]["first_differing_step"] is None
    assert (rows[0]["max_abs_diff_first_step"], rows[0]["max_abs_diff_overall"]) == (0.0, 0.0)
    assert not rows[1]["identical_actions"] and rows[1]["first_differing_step"] == 2
    assert rows[1]["success"] == [True, False] and rows[1]["max_abs_diff_overall"] == 0.3
    assert rows[1]["max_abs_diff_first_step"] == 0.0
    assert not rows[2]["identical_actions"] and rows[2]["first_differing_step"] is None
    assert rows[2]["steps"] == [4, 3]
    assert json.loads(capsys.readouterr().out)["pairs"] == 3


def test_compare_repeats_sees_a_one_unit_difference(data, tmp_path, monkeypatch):
    # As meta.json stores them: 4-decimal values read back from float32 (0.0001 -> 9.999999747378752e-05).
    a = [[0.0, 0.5, -1.0032000541687012]] * 3
    b = [[0.0, 0.5, -1.0032000541687012], [9.999999747378752e-05, 0.5, -1.0032000541687012],
         [0.0, 0.5, -1.0032000541687012]]
    rep = run_compare_repeats(tmp_path, monkeypatch, {(0, 1.0, 1000): (True, a)}, {(0, 1.0, 1000): (True, b)})
    row = rep["rows"][0]
    assert row["first_differing_step"] == 1 and row["identical_actions"] is False
