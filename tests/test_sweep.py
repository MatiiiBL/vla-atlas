"""Tests for the sweep orchestration (atlas/sweep.py) and its CLI (scripts/run_sweep.py).

  PYTHONPATH=.:scripts .venv/bin/python -m pytest tests/test_sweep.py -q

No torch, lerobot, mujoco or simulator is needed: atlas/sweep.py imports torch and lerobot at module level
and registers the LIBERO integration on import, so it is loaded here against stand-ins for those modules
(`_load_sweep`), and the env, the policy and the rollout are fakes. git is used for git_state (skipped
without it).
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import runpy
import shutil
import subprocess
import sys
import time
import types
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
SWEEP_PY = REPO / "atlas" / "sweep.py"
RUN_SWEEP_PY = REPO / "scripts" / "run_sweep.py"


# --- loading atlas/sweep.py without its heavy dependencies ---------------------------------------------------
def _module(name: str, **attrs) -> types.ModuleType:
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


def _unpatched(name: str):
    def f(*a, **k):
        raise AssertionError(f"stand-in {name} called; the test must patch it")
    return f


class _Kwargs:
    """Stand-in for config classes: keeps its arguments."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs


def _load_sweep() -> types.ModuleType:
    import atlas

    integration = _module("atlas.integration", NAME="atlas_libero", register=lambda: None)
    stubs = {
        "atlas.integration": integration,
        "torch": _module("torch", no_grad=nullcontext, mps=SimpleNamespace(synchronize=lambda: None)),
        "lerobot.configs.policies": _module("lerobot.configs.policies", PreTrainedConfig=_Kwargs),
        "lerobot.envs.configs": _module("lerobot.envs.configs", LiberoEnvConfig=_Kwargs),
        "lerobot.envs.factory": _module("lerobot.envs.factory",
                                        make_env_pre_post_processors=_unpatched("make_env_pre_post_processors")),
        "lerobot.policies": _module("lerobot.policies", make_policy=_unpatched("make_policy"),
                                    make_pre_post_processors=_unpatched("make_pre_post_processors")),
        "lerobot.scripts.lerobot_eval": _module("lerobot.scripts.lerobot_eval", rollout=_unpatched("rollout")),
        "lerobot.sim.config": _module("lerobot.sim.config", SimConfig=_Kwargs),
        "lerobot.sim.local_vector_env": _module("lerobot.sim.local_vector_env", LocalVectorEnv=_Kwargs),
        "lerobot.utils.random_utils": _module("lerobot.utils.random_utils", set_seed=_unpatched("set_seed")),
    }
    # Everything is restored afterwards, so other test modules still see the real packages (if installed).
    with pytest.MonkeyPatch.context() as mp:
        for name, mod in stubs.items():
            mp.setitem(sys.modules, name, mod)
        mp.setattr(atlas, "integration", integration, raising=False)
        spec = importlib.util.spec_from_file_location("_atlas_sweep_under_test", SWEEP_PY)
        mod = importlib.util.module_from_spec(spec)
        mp.setitem(sys.modules, spec.name, mod)
        spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def sweep():
    return _load_sweep()


def test_plan_is_seed_major_in_complete_paired_blocks(sweep):
    """Module docstring: repeat (seed) outermost, then initial state, then level, so a sweep stopped early still
    holds complete paired blocks; repeat r of initial state i uses seed seed_base + i + 1000 r (r = 0: the first
    slice's seeds)."""
    levels, inits, repeats = [0.15, 0.6, 1.0, 1.6], list(range(20)), 3
    cfg = sweep.SweepConfig(run_id="t", levels=levels, init_states=inits, repeats=repeats)
    plan = sweep.plan(cfg)
    assert len(plan) == len(levels) * len(inits) * repeats

    blocks = [plan[k:k + len(levels)] for k in range(0, len(plan), len(levels))]
    assert [[lv for lv, _, _ in b] for b in blocks] == [levels] * len(blocks)  # every block has every level
    pairs = [{(i, r) for _, i, r in b} for b in blocks]
    assert all(len(p) == 1 for p in pairs)  # ...of one (initial state, repeat)
    pairs = [p.pop() for p in pairs]
    assert pairs == [(i, r) for r in range(repeats) for i in inits]

    seeds = [sweep.episode_seed(cfg, i, r) for i, r in pairs]
    assert seeds == [1000 + i + 1000 * r for i, r in pairs]
    assert len(set(seeds)) == len(seeds)  # no two (initial state, repeat) pairs share a seed
    assert seeds[:4] == [1000, 1001, 1002, 1003]

    ids = [sweep.episode_id(cfg, *p) for p in plan]
    assert len(set(ids)) == len(ids)  # resume keys on these
    assert sweep.episode_id(cfg, 0.15, 3, 2) == "lighting-0.15_init03_r2"


def _committed_runs():
    out = []
    for s in sorted(glob.glob(str(REPO / "results" / "*" / "summary.json"))):
        if "config" in json.loads(Path(s).read_text()):
            out.append(pytest.param(Path(s).parent, id=Path(s).parent.name))
    return out


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.mark.parametrize("run_dir", _committed_runs())
def test_committed_runs_are_reproduced_by_plan_seeds_and_ids(sweep, run_dir):
    """Every committed run's episodes.jsonl is its config's plan (or, for a run stopped early, a prefix of it):
    same order, ids and seeds. If the id or seed formula drifts, resuming such a run would re-run or skip the
    wrong episodes and pairing with earlier runs would break."""
    cfg = sweep.SweepConfig(**json.loads((run_dir / "summary.json").read_text())["config"])
    recs = _records(run_dir / "episodes.jsonl")
    plan = sweep.plan(cfg)
    assert recs and [e["episode_id"] for e in recs] == [sweep.episode_id(cfg, *p) for p in plan][:len(recs)]
    for e, (lv, i, r) in zip(recs, plan):
        assert (e["level"], e["init_state"], e["repeat"]) == (lv, i, r)
        assert e["seed"] == sweep.episode_seed(cfg, i, r)


def _committed_seeds(exclude_base: int | None = None, only_runs: tuple[str, ...] | None = None) -> set[int]:
    seeds = set()
    for p in glob.glob(str(REPO / "results" / "*" / "episodes.jsonl")):
        if only_runs is not None and Path(p).parent.name not in only_runs:
            continue
        for e in _records(Path(p)):
            base = e["seed"] - e["init_state"] - 1000 * e.get("repeat", 0)
            if base != exclude_base:  # a committed copy of the replication itself (or its paired arm)
                seeds.add(e["seed"])
    return seeds


@pytest.mark.parametrize("name, cfg_kw, stated, fresh_against", [
    # PLAN.md, camera confirmation run: "seeds 10000-10019 and 11000-11019, used by no earlier run"
    ("camera2-7x20x2-fresh",
     dict(factor="camera", levels=[-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0], init_states=list(range(20)),
          repeats=2, seed_base=10000),
     set(range(10000, 10020)) | set(range(11000, 11020)), None),
    # PLAN.md, fine-tuning evaluation: layouts 20-39, "one seed each from base 20000 (seeds 20020-20039, never used)"
    ("camft eval",
     dict(factor="camera", levels=[-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0], init_states=list(range(20, 40)),
          repeats=1, seed_base=20000),
     set(range(20020, 20040)), None),
    # README: colour3, "3 new seeds (4000 + state + 1000 x repeat) that the colour experiment had not used"
    ("colour3-green-3x20x3",
     dict(factor="colour", levels=[0.0, 2.0, 12.0], init_states=list(range(20)), repeats=3, seed_base=4000),
     {4000 + i + 1000 * r for i in range(20) for r in range(3)}, ("colour1-5x4", "colour2-9x20x3")),
])
def test_fresh_seed_replications_use_unused_seeds(sweep, name, cfg_kw, stated, fresh_against):
    cfg = sweep.SweepConfig(run_id=name, **cfg_kw)
    plan = sweep.plan(cfg)
    seeds = {sweep.episode_seed(cfg, i, r) for _, i, r in plan}
    assert seeds == stated
    assert len({sweep.episode_id(cfg, *p) for p in plan}) == len(plan)  # e.g. camera--30 vs camera-30
    assert not seeds & _committed_seeds(exclude_base=cfg.seed_base, only_runs=fresh_against)


# --- provenance -----------------------------------------------------------------------------------------------
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A small committed repo shaped like this one, isolated from the user's git config."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    r = tmp_path / "repo"
    for f in ("atlas/sweep.py", "scripts/run_sweep.py", "pyproject.toml", "viewer/tools/pack.mjs",
              "viewer/public/data/x.json", "results/run/summary.json", "docs/notes.md", "README.md", "atlas_notes.txt"):
        (r / f).parent.mkdir(parents=True, exist_ok=True)
        (r / f).write_text("x\n")
    _git(r, "init", "-q")
    _git(r, "add", "-A")
    _git(r, "commit", "-qm", "init")
    return r


def _git(r: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
                    *args], check=True, capture_output=True)


@needs_git
def test_git_state_clean_tree_names_head(sweep, repo):
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert sweep.git_state(repo) == {"commit": head, "dirty": False, "dirty_code": False, "changed": []}


@needs_git
@pytest.mark.parametrize("path, is_code", [
    ("atlas/sweep.py", True),            # modified tracked file (" M" status)
    ("atlas/new_factor.py", True),       # untracked file
    ("scripts/run_sweep.py", True),
    ("pyproject.toml", True),
    ("viewer/tools/pack.mjs", True),
    ("README.md", False),                # docs, results and viewer data do not change outcomes
    ("docs/notes.md", False),
    ("results/run/summary.json", False),
    ("viewer/public/data/x.json", False),
    ("atlas_notes.txt", False),          # shares a prefix with atlas/ but is not in it
])
def test_git_state_flags_only_code_changes_as_dirty_code(sweep, repo, path, is_code):
    (repo / path).write_text("changed\n")
    st = sweep.git_state(repo)
    assert st["dirty"] is True
    assert st["changed"] == [path]
    assert st["dirty_code"] is is_code


@needs_git
@pytest.mark.parametrize("change", ["rename_into_code", "path_with_space"])
def test_git_state_flags_renames_and_quoted_paths_in_code(sweep, repo, change):
    if change == "rename_into_code":
        _git(repo, "mv", "docs/notes.md", "atlas/notes.py")  # staged: "R  docs/notes.md -> atlas/notes.py"
    else:
        (repo / "atlas" / "new factor.py").write_text("x\n")  # untracked: '?? "atlas/new factor.py"'
    assert sweep.git_state(repo)["dirty_code"] is True


@needs_git
@pytest.mark.parametrize("moved", ["out_of_code", "docs_then_code_edit"])
def test_git_state_sees_intent_to_add_renames(sweep, repo, moved):
    # `git add -N` on a moved file makes git report " R new\0old\0" (rename in the second column).
    if moved == "out_of_code":
        (repo / "atlas").mkdir(exist_ok=True)
        (repo / "atlas" / "foo.py").write_text("x\n")
        _git(repo, "add", "atlas/foo.py")
        _git(repo, "commit", "-qm", "foo")
        (repo / "atlas" / "foo.py").rename(repo / "docs" / "foo.py")
        _git(repo, "add", "-N", "docs/foo.py")
    else:
        (repo / "docs" / "notes.md").rename(repo / "docs" / "A_notes.md")
        _git(repo, "add", "-N", "docs/A_notes.md")
        (repo / "atlas").mkdir(exist_ok=True)
        (repo / "atlas" / "edited.py").write_text("x\n")
    assert sweep.git_state(repo)["dirty_code"] is True


@needs_git
def test_git_state_of_a_folder_inside_another_repo_names_no_commit(sweep, repo):
    """A ZIP of this project unpacked inside some other checkout: that repo's HEAD is not this code."""
    inner = repo / "downloads" / "vla-atlas"
    (inner / "atlas").mkdir(parents=True)
    assert sweep.git_state(inner)["commit"] == ""


@needs_git
def test_git_state_accepts_the_checkout_by_another_name(sweep, repo, tmp_path):
    """A symlink, or on macOS another letter case (cd keeps it as typed): still this project's own checkout."""
    commit = sweep.git_state(repo)["commit"]
    link = tmp_path / "link"
    link.symlink_to(repo, target_is_directory=True)
    assert commit and sweep.git_state(link)["commit"] == commit
    other_case = repo.with_name(repo.name.swapcase())
    if other_case.exists():
        assert sweep.git_state(other_case)["commit"] == commit


def test_machine_info_survives_missing_sysctl(sweep, monkeypatch):
    def no_sysctl(*a, **k):
        raise FileNotFoundError("sysctl")
    monkeypatch.setattr(subprocess, "run", no_sysctl)  # e.g. a Linux host
    info = sweep.machine_info()
    assert info["model"] == "" and info["memory_gb"] == "0"
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: SimpleNamespace(stdout=f"{16 * 2**30}\n"))
    assert sweep.machine_info()["memory_gb"] == "16"


# --- env, policy and recording --------------------------------------------------------------------------------
def test_make_vector_env_starts_the_requested_layout_and_level(sweep, monkeypatch):
    seen = {}
    monkeypatch.setattr(sweep, "SimConfig", SimpleNamespace(resolve=lambda s: seen.setdefault("settings", s)))
    monkeypatch.setattr(sweep, "LocalVectorEnv", lambda resolved, **k: seen.setdefault("vec", (resolved, k)))
    cfg = sweep.SweepConfig(run_id="t", suite="libero_spatial", task_id=3, factor="camera", max_steps=99,
                            observation_size=256)
    sweep.make_vector_env(cfg, -20.0, 7)
    s = seen["settings"]
    assert s["type"] == "atlas_libero" and s["task"] == "libero_spatial"
    kw = s["kwargs"]
    assert (kw["factor"], kw["level"], kw["first_init_state"], kw["task_id"]) == ("camera", -20.0, 7, 3)
    assert kw["init_states"] is True and kw["episode_length"] == 99
    assert (kw["gym_kwargs"]["observation_height"], kw["gym_kwargs"]["observation_width"]) == (256, 256)
    assert seen["vec"][1] == {"num_envs": 1, "task_group": "libero_spatial", "task_id": 3}


@pytest.mark.parametrize("override", [None, 5])
def test_load_policy_overrides_only_what_is_set(sweep, monkeypatch, override):
    pcfg = SimpleNamespace(n_action_steps=1, device="cpu", pretrained_path=None)
    policy = SimpleNamespace(eval=lambda: setattr(policy, "evaluated", True), config=SimpleNamespace(device="mps"))
    got = {}
    monkeypatch.setattr(sweep, "PreTrainedConfig", SimpleNamespace(from_pretrained=lambda p: pcfg))
    monkeypatch.setattr(sweep, "make_policy", lambda cfg, env_cfg: policy)
    monkeypatch.setattr(sweep, "make_pre_post_processors", lambda **k: got.update(k) or ("pre", "post"))
    monkeypatch.setattr(sweep, "make_env_pre_post_processors", lambda **k: ("env_pre", "env_post"))
    cfg = sweep.SweepConfig(run_id="t", policy_path="/models/smolvla", device="mps", n_action_steps=override)
    out = sweep.load_policy(cfg, env_cfg=object())
    assert out == (policy, pcfg, "pre", "post", "env_pre", "env_post")
    assert pcfg.n_action_steps == (1 if override is None else override)  # None keeps the checkpoint's own
    assert pcfg.device == "mps" and pcfg.pretrained_path == Path("/models/smolvla")
    assert policy.evaluated
    assert got["preprocessor_overrides"]["device_processor"] == {"device": "mps"}


def test_write_mp4_streams_frames_as_wxh_rgb24(sweep, monkeypatch, tmp_path):
    class FakeProc:
        rc = 0

        def __init__(self, cmd, stdin):
            FakeProc.cmd, self.buf = cmd, bytearray()
            self.stdin = SimpleNamespace(write=self.buf.extend, close=lambda: None)
            FakeProc.last = self

        def wait(self):
            return FakeProc.rc

    monkeypatch.setattr(subprocess, "Popen", FakeProc)
    frames = [np.full((4, 6, 3), k, dtype=np.uint8) for k in range(3)]  # h=4, w=6
    sweep.write_mp4(frames, tmp_path / "a.mp4")
    cmd = FakeProc.cmd
    assert cmd[0] == "ffmpeg" and cmd[cmd.index("-s") + 1] == "6x4" and cmd[-1] == str(tmp_path / "a.mp4")
    assert bytes(FakeProc.last.buf) == b"".join(f.tobytes() for f in frames)
    FakeProc.rc = 1
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        sweep.write_mp4(frames, tmp_path / "b.mp4")


class _T:
    """The slice of a torch tensor that run_episode uses: indexing and .numpy()."""

    def __init__(self, a):
        self.a = np.asarray(a)

    def __getitem__(self, i):
        return _T(self.a[i])

    def numpy(self):
        return self.a


class _Inner:
    task_description = "pick up the black bowl"

    def __init__(self, init_state, nbody=5):
        self.init_state, self.nbody, self.t = init_state, nbody, 0
        self.export_stock_scene_to = None
        self.factor_info = {"scale": 0.5}

    def atlas_snapshot(self):
        self.t += 1
        return {"xpos": np.full((self.nbody, 3), float(self.t)), "xquat": np.tile([1.0, 0, 0, 0], (self.nbody, 1))}

    def atlas_init_state_id(self):
        return self.init_state


class _Vec:
    def __init__(self, init_state):
        self._envs = [_Inner(init_state)]
        self.descriptor = SimpleNamespace(max_episode_steps=220)
        self.closed = False

    def render(self):
        return [np.zeros((4, 6, 3), np.uint8)]

    def close(self):
        self.closed = True


class _Policy:
    def __init__(self):
        self.n = 0

    def select_action(self, obs):
        self.n += 1
        return obs


@pytest.fixture
def episode(sweep, monkeypatch, tmp_path):
    """run_episode against a fake env and rollout: T policy steps, success from `success` (per step)."""
    h = SimpleNamespace(seeds=[], set_seed=[], vecs=[], videos=[], syncs=0, raise_in_rollout=None)

    def make_vector_env(cfg, level, init_state):
        h.vecs.append(_Vec(init_state))
        return h.vecs[-1]

    def rollout(vec, policy, env_pre, env_post, pre, post, seeds, render_callback):
        h.seeds.append(seeds)
        h.export_at_rollout = vec._envs[0].export_stock_scene_to
        h.wrapped = policy.select_action
        render_callback(vec)  # the reset frame
        for _ in range(len(h.success)):
            policy.select_action({})
            render_callback(vec)
        if h.raise_in_rollout:
            raise h.raise_in_rollout
        return {"action": _T(h.actions[None]), "success": _T(np.asarray(h.success)[None])}

    def sync():
        h.syncs += 1

    monkeypatch.setattr(sweep, "make_vector_env", make_vector_env)
    monkeypatch.setattr(sweep, "rollout", rollout)
    monkeypatch.setattr(sweep, "set_seed", h.set_seed.append)
    monkeypatch.setattr(sweep, "write_mp4", lambda frames, path: h.videos.append((len(frames), path)))
    monkeypatch.setattr(sweep.torch.mps, "synchronize", sync)

    def run(cfg, level, init_state, repeat, export=False, success=(False, False, True, True)):
        h.success = list(success)
        h.actions = np.arange(len(success) * 7, dtype=np.float64).reshape(-1, 7) / 3
        return sweep.run_episode(cfg, level, init_state, repeat, h.policy, "pre", "post", "env_pre", "env_post",
                                 tmp_path, export_scene_once=export)
    h.run, h.policy, h.dir = run, _Policy(), tmp_path
    return h


def test_run_episode_records_a_paired_seeded_episode(sweep, episode):
    cfg = sweep.SweepConfig(run_id="t", factor="lighting", levels=[0.6, 1.6], init_states=[3], repeats=2)
    res = episode.run(cfg, 1.6, 3, 1)
    seed = 1000 + 3 + 1000 * 1
    assert episode.seeds == [[seed]] and episode.set_seed == [seed]
    episode.run(cfg, 0.6, 3, 1)
    assert episode.seeds[1] == [seed]  # same seed at another level: paired

    ep_dir = episode.dir / "episodes" / "lighting-1.6_init03_r1"
    meta = json.loads((ep_dir / "meta.json").read_text())
    assert res == {k: v for k, v in meta.items() if k != "actions"}
    assert (meta["episode_id"], meta["level"], meta["init_state"], meta["repeat"], meta["seed"]) == \
        ("lighting-1.6_init03_r1", 1.6, 3, 1, seed)
    assert meta["success"] is True and meta["success_step"] == 3  # first successful step, counted from 1
    assert meta["n_steps"] == 4 and meta["n_policy_calls"] == 4
    assert meta["max_steps"] == 220  # cfg.max_steps None: the suite's own limit, from the env
    assert meta["instruction"] == "pick up the black bowl" and meta["factor_info"] == {"scale": 0.5}
    assert meta["actions"] == np.round(episode.actions, 4).tolist() and len(meta["action_names"]) == 7

    poses = np.load(ep_dir / "poses.npy")
    assert poses.dtype == np.float32 and poses.shape == (4 + 1, 5, 7)  # (T+1, nbody, pos + quat)
    assert poses[0, 0].tolist() == [1, 1, 1, 1, 0, 0, 0] and poses[-1, 0, 0] == 5
    assert episode.videos[0] == (5, ep_dir / "agentview.mp4")
    assert episode.vecs[0].closed
    assert episode.syncs == 8  # device "mps": every policy call is synchronised before it is timed


def test_run_episode_failure_and_explicit_step_limit(sweep, episode):
    cfg = sweep.SweepConfig(run_id="t", device="cpu", max_steps=50)
    res = episode.run(cfg, 1.0, 0, 0, success=(False,) * 6)
    assert res["success"] is False and res["success_step"] is None
    assert res["max_steps"] == 50 and res["n_steps"] == 6
    assert episode.syncs == 0


def test_run_episode_times_the_policy_and_restores_it(sweep, episode):
    cfg = sweep.SweepConfig(run_id="t", device="cpu")
    res = episode.run(cfg, 1.0, 0, 0, export=True)
    assert res["n_policy_calls"] == episode.policy.n == 4  # every call went through the timing wrapper...
    assert episode.policy.select_action.__func__ is _Policy.select_action  # ...and the policy got its own back
    assert episode.export_at_rollout == episode.dir / "scene"
    episode.run(cfg, 1.0, 1, 0, export=False)
    assert episode.export_at_rollout is None

    episode.raise_in_rollout = RuntimeError("sim crashed")
    with pytest.raises(RuntimeError, match="sim crashed"):
        episode.run(cfg, 1.0, 2, 0)
    assert episode.policy.select_action.__func__ is _Policy.select_action


# --- run_sweep: resume, sessions, deadlines -------------------------------------------------------------------
class Crash(Exception):
    pass


@pytest.fixture
def harness(sweep, monkeypatch, tmp_path):
    """run_sweep with a fake policy and a fake run_episode that honours the real one's contract: it writes
    episodes/<id>/meta.json, exports the scene when asked, and returns the record (without actions)."""
    h = SimpleNamespace(calls=[], exports=[], loads=0, env_cfgs=[], crash_after=None, clock=None, episode_s=100.0,
                        git={"commit": "c0ffee", "dirty": False, "dirty_code": False, "changed": []},
                        run_dir=tmp_path / "runs" / "t", repo=tmp_path)

    def load_policy(cfg, env_cfg):
        h.loads += 1
        h.env_cfgs.append(env_cfg.kwargs)
        pcfg = SimpleNamespace(type="smolvla", n_action_steps=1, chunk_size=50, num_steps=10)
        return object(), pcfg, "pre", "post", "env_pre", "env_post"

    def run_episode(cfg, level, init_state, repeat, policy, pre, post, env_pre, env_post, run_dir,
                    export_scene_once):
        if h.crash_after is not None and len(h.calls) >= h.crash_after:
            raise Crash("process died mid-episode")
        ep = sweep.episode_id(cfg, level, init_state, repeat)
        h.calls.append(ep)
        h.exports.append(export_scene_once)
        if export_scene_once:
            (run_dir / "scene").mkdir(parents=True, exist_ok=True)
            (run_dir / "scene" / "scene.json").write_text("{}")
        (run_dir / "episodes" / ep).mkdir(parents=True, exist_ok=True)
        (run_dir / "episodes" / ep / "meta.json").write_text("{}")
        if h.clock is not None:
            h.clock[0] += h.episode_s
        return {"episode_id": ep, "level": level, "init_state": init_state, "repeat": repeat,
                "seed": sweep.episode_seed(cfg, init_state, repeat), "success": True, "n_steps": 10,
                "wall_s": 1.0, "policy_ms_median": 1.0}

    monkeypatch.setattr(sweep, "load_policy", load_policy)
    monkeypatch.setattr(sweep, "run_episode", run_episode)
    monkeypatch.setattr(sweep, "git_state", lambda repo: dict(h.git))
    monkeypatch.setattr(sweep, "machine_info", lambda: {"model": "test"})

    def run(cfg, **kw):
        return sweep.run_sweep(cfg, h.run_dir, h.repo, **kw)

    def log():
        return [e["episode_id"] for e in _records(h.run_dir / "episodes.jsonl")]

    def header():
        return json.loads((h.run_dir / "run.json").read_text())

    h.run, h.log, h.header = run, log, header
    return h


def _cfg(sweep, **kw):
    base = dict(run_id="t", factor="lighting", levels=[0.5, 1.0, 1.5], init_states=[0, 1], repeats=2,
                policy_path="/models/smolvla")
    return sweep.SweepConfig(**{**base, **kw})


def test_fresh_run_records_every_episode_once_in_plan_order(sweep, harness):
    cfg = _cfg(sweep)
    planned = [sweep.episode_id(cfg, *p) for p in sweep.plan(cfg)]
    results = harness.run(cfg)
    assert harness.calls == planned and harness.log() == planned
    assert [r["episode_id"] for r in results] == planned
    assert harness.exports == [True] + [False] * (len(planned) - 1)  # the scene is exported once per run
    assert harness.env_cfgs == [{"task": "libero_spatial", "task_ids": [0], "observation_height": 360,
                                 "observation_width": 360}]

    h = harness.header()
    assert h["config"] == asdict(cfg)
    assert h["git"] == harness.git and h["git"]["commit"] == "c0ffee"
    assert h["policy"] == {"type": "smolvla", "n_action_steps": 1, "chunk_size": 50, "num_steps": 10}
    assert h["machine"] == {"model": "test"}
    assert set(h["versions"]) == {"lerobot", "torch", "transformers", "mujoco", "robosuite", "hf-libero", "numpy"}
    assert len(h["sessions"]) == 1 and h["sessions"][0]["skipped"] == 0
    assert h["started"] == h["sessions"][0]["started"]


@pytest.mark.parametrize("repeated", [dict(init_states=[0, 1, 1]), dict(levels=[0.5, 1.0, 1.0]),
                                      dict(levels=[1.0, 1.0000001])])  # two levels, one id (ids use %g)
def test_a_plan_with_the_same_episode_twice_is_refused(sweep, harness, repeated):
    """The second copy would overwrite the first one's files and be counted as another episode."""
    with pytest.raises(SystemExit, match="more than once"):
        harness.run(_cfg(sweep, **repeated))
    assert harness.loads == 0 and harness.calls == [] and not harness.run_dir.exists()


def test_existing_run_is_not_continued_without_resume(sweep, harness):
    cfg = _cfg(sweep)
    harness.run(cfg)
    before = (harness.run_dir / "run.json").read_text()
    harness.calls.clear()
    with pytest.raises(SystemExit, match="--resume"):
        harness.run(cfg)
    assert harness.calls == [] and harness.loads == 1  # refused before loading the policy again
    assert (harness.run_dir / "run.json").read_text() == before  # no session recorded


def test_resume_after_a_crash_neither_duplicates_nor_drops_episodes(sweep, harness):
    cfg = _cfg(sweep)
    planned = [sweep.episode_id(cfg, *p) for p in sweep.plan(cfg)]
    harness.crash_after = 5
    with pytest.raises(Crash):
        harness.run(cfg, resume=True)  # overnight.sh always passes --resume, also on the first start
    assert harness.log() == planned[:5]

    harness.crash_after, harness.calls, harness.exports = None, [], []
    harness.git = {"commit": "beef", "dirty": False, "dirty_code": False, "changed": []}
    results = harness.run(cfg, resume=True)
    assert harness.calls == planned[5:]  # only what was missing, in plan order
    assert harness.log() == planned
    assert sorted(r["episode_id"] for r in results) == sorted(planned)
    assert not any(harness.exports)  # the first session already exported the scene

    h = harness.header()
    assert [s["skipped"] for s in h["sessions"]] == [0, 5]
    assert [s["git"]["commit"] for s in h["sessions"]] == ["c0ffee", "beef"]  # each session's code is recorded
    assert h["git"]["commit"] == "c0ffee"  # the header keeps the first session's


@pytest.mark.parametrize("change", [dict(levels=[0.5, 1.0]), dict(seed_base=2000), dict(n_action_steps=5),
                                    dict(policy_path="/models/other")])
def test_resume_refuses_different_settings_before_loading_the_policy(sweep, harness, change):
    harness.crash_after = 2
    with pytest.raises(Crash):
        harness.run(_cfg(sweep), resume=True)
    before = (harness.run_dir / "run.json").read_text()
    harness.crash_after = None
    with pytest.raises(SystemExit, match="config differs"):
        harness.run(_cfg(sweep, **change), resume=True)
    assert harness.loads == 1 and len(harness.calls) == 2
    assert (harness.run_dir / "run.json").read_text() == before


def test_resume_reruns_a_logged_episode_whose_files_are_missing(sweep, harness):
    cfg = _cfg(sweep)
    planned = [sweep.episode_id(cfg, *p) for p in sweep.plan(cfg)]
    harness.crash_after = 4
    with pytest.raises(Crash):
        harness.run(cfg, resume=True)
    (harness.run_dir / "episodes" / planned[1] / "meta.json").unlink()
    harness.crash_after, harness.calls = None, []
    results = harness.run(cfg, resume=True)
    assert harness.calls == [planned[1]] + planned[4:]
    assert sorted(r["episode_id"] for r in results) == sorted(planned)
    assert harness.header()["sessions"][1]["skipped"] == 3


def test_resume_leaves_one_log_line_per_episode(sweep, harness):
    cfg = _cfg(sweep)
    planned = [sweep.episode_id(cfg, *p) for p in sweep.plan(cfg)]
    harness.crash_after = 4
    with pytest.raises(Crash):
        harness.run(cfg, resume=True)
    (harness.run_dir / "episodes" / planned[1] / "meta.json").unlink()
    harness.crash_after = None
    harness.run(cfg, resume=True)
    log = harness.log()
    assert sorted(log) == sorted(planned)


def test_deadline_stops_cleanly_and_resume_finishes(sweep, harness, monkeypatch):
    """No episode starts unless it still has reserve_s before the deadline; everything run so far is recorded,
    and the deadline is not part of the config, so the resumed run may drop or change it."""
    clock = [0.0]
    monkeypatch.setattr(sweep, "time", SimpleNamespace(time=lambda: clock[0], strftime=time.strftime,
                                                       localtime=time.localtime, perf_counter=time.perf_counter))
    harness.clock, harness.episode_s = clock, 100.0
    cfg = _cfg(sweep, init_states=[0, 1, 2, 3, 4])  # 30 episodes
    planned = [sweep.episode_id(cfg, *p) for p in sweep.plan(cfg)]

    with pytest.raises(sweep.DeadlineReached):
        harness.run(cfg, resume=True, deadline=1000.0, reserve_s=200.0)
    # starts at t = 0, 100, ..., 800 (800 + 200 is not past 1000); at 900 it stops
    assert harness.log() == planned[:9]

    clock[0] = 5000.0
    with pytest.raises(sweep.DeadlineReached):  # already too late: nothing starts, nothing is lost
        harness.run(cfg, resume=True, deadline=5100.0, reserve_s=240.0)
    assert harness.log() == planned[:9]

    harness.run(cfg, resume=True)
    assert harness.log() == planned
    assert [s["skipped"] for s in harness.header()["sessions"]] == [0, 9, 9]


# --- scripts/run_sweep.py -------------------------------------------------------------------------------------
@pytest.fixture
def cli(sweep, monkeypatch, tmp_path):
    """Runs scripts/run_sweep.py as __main__ against a fake atlas.sweep (the real SweepConfig) and atlas.paths."""
    import atlas

    h = SimpleNamespace(calls=[], git_repos=[], raise_=None,
                        git={"commit": "c0ffee", "dirty": False, "dirty_code": False, "changed": []})

    def run_sweep(cfg, run_dir, repo, resume=False, deadline=None, reserve_s=240.0):
        h.calls.append(SimpleNamespace(cfg=cfg, run_dir=run_dir, repo=repo, resume=resume, deadline=deadline,
                                       reserve_s=reserve_s))
        if h.raise_:
            raise h.raise_
        return []

    def git_state(repo):
        h.git_repos.append(repo)
        return h.git

    fake_sweep = _module("atlas.sweep", SweepConfig=sweep.SweepConfig, DeadlineReached=sweep.DeadlineReached,
                         git_state=git_state, run_sweep=run_sweep)
    fake_paths = _module("atlas.paths", DATA=tmp_path / "data",
                         SMOLVLA_LIBERO=tmp_path / "data" / "models" / "smolvla_libero")
    for name, mod in (("sweep", fake_sweep), ("paths", fake_paths)):
        monkeypatch.setitem(sys.modules, f"atlas.{name}", mod)
        monkeypatch.setattr(atlas, name, mod, raising=False)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["run_sweep.py", *argv])
        runpy.run_path(str(RUN_SWEEP_PY), run_name="__main__")

    h.run, h.data = run, tmp_path / "data"
    return h


ARGS = ("--run-id", "camera9", "--factor", "camera", "--levels", "-10", "0", "10", "--init-states", "0", "1", "2")


def test_cli_builds_the_config_and_run_dir(sweep, cli):
    cli.run(*ARGS, "--repeats", "2", "--seed-base", "10000", "--task-id", "3", "--n-action-steps", "5",
            "--max-steps", "300", "--device", "cpu")
    c, = cli.calls
    assert c.cfg == sweep.SweepConfig(run_id="camera9", suite="libero_spatial", task_id=3, factor="camera",
                                      levels=[-10.0, 0.0, 10.0], init_states=[0, 1, 2], repeats=2, seed_base=10000,
                                      policy_path=str(cli.data / "models" / "smolvla_libero"), device="cpu",
                                      n_action_steps=5, max_steps=300)
    assert c.run_dir == cli.data / "runs" / "camera9"
    assert c.repo == REPO and cli.git_repos == [REPO]  # provenance is read from this repo
    assert (c.resume, c.deadline, c.reserve_s) == (False, None, 240.0)

    cli.run(*ARGS, "--resume", "--reserve-s", "120")
    assert (cli.calls[1].resume, cli.calls[1].reserve_s) == (True, 120.0)
    assert cli.calls[1].cfg.repeats == 1 and cli.calls[1].cfg.seed_base == 1000 and cli.calls[1].cfg.n_action_steps is None


@pytest.mark.parametrize("dirty_code, allow, runs", [(True, False, False), (True, True, True), (False, False, True)])
def test_cli_refuses_uncommitted_code_unless_allowed(cli, dirty_code, allow, runs):
    cli.git = {"commit": "c0ffee", "dirty": True, "dirty_code": dirty_code,
               "changed": ["atlas/sweep.py" if dirty_code else "README.md"]}
    argv = ARGS + (("--allow-dirty",) if allow else ())
    if runs:
        cli.run(*argv)
    else:
        with pytest.raises(SystemExit, match="--allow-dirty"):
            cli.run(*argv)
    assert len(cli.calls) == int(runs)


def _set_clock(monkeypatch, now: str) -> None:
    t = time.mktime(time.strptime(now, "%Y-%m-%d %H:%M"))
    strftime = time.strftime
    monkeypatch.setattr(time, "time", lambda: t)
    monkeypatch.setattr(time, "strftime", lambda fmt, when=None: strftime(fmt, when or time.localtime(t)))


def test_cli_refuses_to_run_without_a_commit_to_name(cli):
    """Outside a git checkout (a ZIP download) there is no commit, so nothing could say what code ran."""
    cli.git = {"commit": "", "dirty": False, "dirty_code": False, "changed": []}
    with pytest.raises(SystemExit, match="--allow-dirty"):
        cli.run(*ARGS)
    assert cli.calls == []
    cli.run(*ARGS, "--allow-dirty")
    assert len(cli.calls) == 1


def test_cli_stop_by_sets_the_deadline_and_exits_3_when_reached(sweep, cli, monkeypatch):
    _set_clock(monkeypatch, "2026-12-08 01:00")
    cli.run(*ARGS, "--stop-by", "2026-12-08 07:30")
    assert cli.calls[0].deadline == time.mktime(time.strptime("2026-12-08 07:30", "%Y-%m-%d %H:%M"))

    cli.run(*ARGS, "--stop-by", "07:45")  # documented: HH:MM is today
    assert cli.calls[1].deadline == time.mktime(time.strptime("2026-12-08 07:45", "%Y-%m-%d %H:%M"))

    cli.raise_ = sweep.DeadlineReached("stopping")
    with pytest.raises(SystemExit) as e:
        cli.run(*ARGS, "--stop-by", "07:45", "--resume")
    assert e.value.code == 3  # overnight wrappers tell "stopped by the deadline" from a failure by this

    cli.raise_ = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        cli.run(*ARGS)


def test_cli_stop_by_already_past_today_says_so_before_loading_anything(cli, monkeypatch, capsys):
    """Started at 22:00 with "--stop-by 07:45": today's 07:45 is gone, so nothing could run. It used to load the
    policy and stop with "0 episodes recorded". Still exit 3: scripts/safety_pilot.sh passes a bare HH:MM cutoff
    and takes 3 as "past the cutoff"."""
    _set_clock(monkeypatch, "2026-12-07 22:00")
    with pytest.raises(SystemExit) as e:
        cli.run(*ARGS, "--stop-by", "07:45")
    assert e.value.code == 3 and cli.calls == []
    assert '--stop-by "2026-12-08 07:45"' in capsys.readouterr().err  # what to pass for tomorrow morning


# --- quantisation (--quant) -----------------------------------------------------------------------------------
@pytest.fixture
def fake_quantize(monkeypatch):
    """A stand-in atlas.quantize (the real one needs torch): records what it was asked to quantise."""
    import atlas

    calls = []

    def quantize_policy(policy, arm):
        calls.append((policy, arm))
        return {"arm": arm, "quantised_modules": 3}

    def parse_arm(name):
        if name not in ("fp32", "fp32lin", "w8", "w4", "w8a8", "w4a8"):
            raise ValueError(f"unknown quantisation arm {name!r}")
        return name

    mod = _module("atlas.quantize", quantize_policy=quantize_policy, parse_arm=parse_arm)
    monkeypatch.setitem(sys.modules, "atlas.quantize", mod)
    monkeypatch.setattr(atlas, "quantize", mod, raising=False)
    return calls


def test_fp32_run_is_written_as_before_quantisation_existed(sweep, harness, fake_quantize):
    cfg = _cfg(sweep)
    harness.run(cfg)
    harness.run(_cfg(sweep, levels=[0.5, 1.0, 1.5]), resume=True, quant="fp32")  # explicit fp32 resumes it
    h = harness.header()
    assert fake_quantize == []  # the policy was never handed to the quantiser
    assert "quant" not in h and "quantization" not in h
    assert h["config"] == asdict(cfg) and "quant" not in h["config"]


def test_quantised_run_records_its_arm_and_refuses_another_on_resume(sweep, harness, fake_quantize):
    cfg = _cfg(sweep)
    harness.crash_after = 2
    with pytest.raises(Crash):
        harness.run(cfg, resume=True, quant="w8a8")
    assert len(fake_quantize) == 1 and fake_quantize[0][1] == "w8a8"
    h = harness.header()
    assert h["quant"] == "w8a8" and h["quantization"] == {"arm": "w8a8", "quantised_modules": 3}
    assert h["config"] == asdict(cfg)  # the arm is not in the config

    harness.crash_after = None
    for other in ("fp32", "w8"):
        with pytest.raises(SystemExit, match="quantisation differs"):
            harness.run(cfg, resume=True, quant=other)
    assert harness.loads == 1  # refused before loading the policy
    harness.run(cfg, resume=True, quant="w8a8")
    assert harness.log() == [sweep.episode_id(cfg, *p) for p in sweep.plan(cfg)]
    assert [arm for _, arm in fake_quantize] == ["w8a8", "w8a8"]  # every session quantises the fresh policy


def test_fp32_run_recorded_before_quantisation_existed_cannot_resume_quantised(sweep, harness, fake_quantize):
    harness.crash_after = 1
    with pytest.raises(Crash):
        harness.run(_cfg(sweep), resume=True)
    harness.crash_after = None
    with pytest.raises(SystemExit, match="quantisation differs"):
        harness.run(_cfg(sweep), resume=True, quant="w4")
    assert fake_quantize == []


def test_cli_quant(sweep, cli, monkeypatch, fake_quantize):
    seen = []

    def run_sweep(cfg, run_dir, repo, resume=False, deadline=None, reserve_s=240.0, **kw):
        seen.append(kw)
        return []

    monkeypatch.setattr(sys.modules["atlas.sweep"], "run_sweep", run_sweep)
    cli.run(*ARGS, "--quant", "w4a8")
    cli.run(*ARGS, "--quant", "fp32")
    cli.run(*ARGS)
    assert seen == [{"quant": "w4a8"}, {}, {}]  # fp32 calls run_sweep exactly as before
    with pytest.raises(SystemExit, match="unknown quantisation arm"):
        cli.run(*ARGS, "--quant", "int8")
    assert len(seen) == 3 and len(cli.git_repos) == 3  # a bad arm fails before anything else


def test_config_key_ignores_absent_obstacle(sweep):
    """Runs recorded before the `obstacle` field existed still resume; an in-path obstacle changes the key."""
    old = {"run_id": "x", "shield": {"mode": "monitor"}}
    assert sweep.config_key({**old, "obstacle": None}) == sweep.config_key(old)
    assert sweep.config_key({**old, "obstacle": "inpath"}) != sweep.config_key(old)
