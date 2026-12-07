"""The fine-tuning pipeline's bookkeeping, beyond tests/test_finetune.py: config loading, the LR schedule,
the training loop's checkpoint / resume / stop-by / export logic (driven by a 2-parameter stand-in policy on
tiny fake renders, CPU only), validation, demo extraction (a fake h5py) and render.py's output layout (a fake
env: no simulator is built).

  PYTHONPATH=. .venv/bin/python -m pytest tests/test_finetune_logic.py -q
"""
import gc
import json
import signal
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # light CI installs no torch

from atlas.finetune import data as D  # noqa: E402
from atlas.finetune import demos as DM  # noqa: E402
from atlas.finetune import train as T  # noqa: E402
from atlas.finetune.jpeg import decode, encode  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
# train.main() leaves train.jsonl / val.jsonl open (closed at exit): quiet that here
pytestmark = pytest.mark.filterwarnings("ignore::ResourceWarning")


# --- config and schedule -----------------------------------------------------------------------------------
def test_overrides_win_over_the_config_file(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: render\nsteps: 4000\nlr: 3.0e-5\ntasks: null\n")
    cfg = T.load_config(p, ["steps=10", "tasks=[0, 3]", "renders=/a/b=c"])
    assert cfg.steps == 10 and cfg.tasks == [0, 3] and cfg.lr == 3e-5 and cfg.name == "render"
    assert cfg.renders == "/a/b=c"  # split at the first '=' only


@pytest.mark.xfail(strict=True, reason="BUG: train.py:71 parses --set values with PyYAML (YAML 1.1), which reads "
                   "'3e-5' (no decimal point) as the string '3e-5'; load_config accepts it for a float field")
def test_override_floats_in_exponent_notation_are_numbers():
    cfg = T.load_config(None, ["lr=3e-5", "min_lr=3e-6"])
    assert cfg.lr == 3e-5 and cfg.min_lr == 3e-6


def test_lr_schedule_of_the_shipped_arms():
    cfg = T.load_config(REPO / "configs" / "finetune" / "render.yaml", [])
    assert (cfg.steps, cfg.warmup, cfg.lr, cfg.min_lr) == (4000, 200, 3e-5, 3e-6)  # as pre-registered in PLAN.md
    assert T.lr_at(cfg, cfg.warmup - 1) == pytest.approx(cfg.lr)  # warm-up ends at the peak ...
    assert T.lr_at(cfg, cfg.warmup) == pytest.approx(cfg.lr)  # ... where the cosine starts
    quarter = cfg.warmup + (cfg.steps - cfg.warmup) // 4  # cosine: 85% of the range still left here (linear: 75%)
    assert T.lr_at(cfg, quarter) == pytest.approx(cfg.min_lr + (cfg.lr - cfg.min_lr) * (1 + 2 ** -0.5) / 2)
    assert T.lr_at(cfg, cfg.steps - 1) == pytest.approx(cfg.min_lr, rel=1e-3)
    assert T.lr_at(cfg, cfg.steps + 500) == cfg.min_lr  # held at the floor past the end
    assert T.lr_at(T.TrainConfig(warmup=0, steps=10, lr=1.0), 0) == 1.0  # no warm-up: no division by zero


def test_resumable_order_reshuffles_every_epoch_and_rejects_an_oversized_batch():
    o = T.ResumableOrder(n=12, seed=3)
    b = [x for _, x in zip(range(6), o.batches(0, 4))]  # 3 batches per epoch
    e0, e1 = sum(b[:3], []), sum(b[3:], [])
    assert sorted(e0) == sorted(e1) == list(range(12)) and e0 != e1
    assert b != [x for _, x in zip(range(6), T.ResumableOrder(12, seed=4).batches(0, 4))]
    with pytest.raises(ValueError):
        next(T.ResumableOrder(3, 0).batches(0, 4))


# --- fake renders (render.py's layout) ----------------------------------------------------------------------
ANGLES = [0.0, -20.0, 20.0]


def write_renders(root: Path, demos=(0, 1, 9), steps=8) -> Path:
    """task0/demo<j>.{bin,npz}: 2 rotated slots; state[t, 0] and action[t] differ per demo and step."""
    task = root / "task0"
    task.mkdir(parents=True)
    for j in demos:
        blob, index = bytearray(), np.zeros((1 + len(ANGLES), steps, 2), np.int64)
        for s in range(1 + len(ANGLES)):
            for t in range(steps):
                b = encode(np.full((8, 8, 3), 20 * s + t, np.uint8))
                index[s, t] = (len(blob), len(b))
                blob.extend(b)
        (task / f"demo{j:03d}.bin").write_bytes(bytes(blob))
        state = np.zeros((steps, 8), np.float32)
        state[:, 0] = 1 + j + np.arange(steps) / steps
        action = np.repeat(((j + 1) * np.arange(1, steps + 1, dtype=np.float32) / steps)[:, None], 7, 1)
        np.savez(task / f"demo{j:03d}.npz", index=index, state=state, action=action, angles=np.array(ANGLES),
                 replay_success=True, task=0, language="pick it")
    return root


def test_validation_views_are_the_held_out_demos_at_each_slot(tmp_path):
    views = T.val_views(T.TrainConfig(), write_renders(tmp_path))
    assert [n for n, _ in views] == ["stock", "slot1", "slot2"]
    for k, (_, ds) in enumerate(views):
        assert [d["demo"] for d in ds.demos] == [9]  # demos 9 mod 10 only
        assert {ds[i]["angle"] for i in range(len(ds))} == {ANGLES[k]}


def test_validation_is_a_sample_weighted_mean_with_fixed_noise():
    class Five:  # sample i: state i, angle +-i
        def __len__(self):
            return 5

        def __getitem__(self, i):
            return {"observation.state": torch.tensor([float(i)]), "action": torch.zeros(D.CHUNK, 7),
                    "angle": (-1) ** i * float(i), "warped": False}

    calls = []

    class Policy(torch.nn.Module):
        config = SimpleNamespace(chunk_size=D.CHUNK, max_action_dim=7)

        def forward(self, b, noise, time):
            calls.append((self.training, noise, time))
            return b["observation.state"].mean(), {}

    def pre(b):
        assert "angle" not in b and "warped" not in b  # bookkeeping keys never reach the policy
        return b

    cfg = T.TrainConfig(batch_size=2, val_samples=5, device="cpu")
    policy = Policy().train()
    rng = torch.get_rng_state()
    out = T.validate(policy, pre, [("stock", Five())], cfg)
    assert out["stock"]["loss"] == pytest.approx(2.0)  # mean of 0..4 over batches of 2, 2, 1 (not 2.33)
    assert out["stock"]["mean_abs_angle"] == pytest.approx(2.0)
    assert policy.training and not any(training for training, _, _ in calls)
    assert calls[0][1].shape == (2, D.CHUNK, 7)
    assert torch.equal(torch.get_rng_state(), rng)  # validation leaves the training RNG stream alone
    first = calls[:]
    calls.clear()
    T.validate(policy, pre, [("stock", Five())], cfg)
    assert all(torch.equal(a[1], b[1]) and torch.equal(a[2], b[2]) for a, b in zip(first, calls))


def test_export_replaces_the_policy_and_carries_only_the_base_processors(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    keep = ["policy_postprocessor.json", "policy_preprocessor.json",
            "policy_preprocessor_step_5_normalizer_processor.safetensors"]
    for f in keep + ["model.safetensors", "README.md"]:
        (base / f).write_text(f"base {f}")
    out = tmp_path / "run"
    (out / "policy").mkdir(parents=True)
    (out / "policy" / "stale.txt").write_text("last night's export")
    (out / "policy.tmp").mkdir()
    (out / "policy.tmp" / "partial").write_text("left by a crashed export")

    def save_pretrained(p):
        p.mkdir()
        (p / "model.safetensors").write_text("fine-tuned")

    T.export_policy(SimpleNamespace(save_pretrained=save_pretrained), T.TrainConfig(base_policy=str(base)), out)
    assert sorted(f.name for f in (out / "policy").iterdir()) == sorted(keep + ["model.safetensors"])
    assert (out / "policy" / "model.safetensors").read_text() == "fine-tuned"
    assert not (out / "policy.tmp").exists()


# --- the training loop, with a stand-in policy ------------------------------------------------------------
class TinyPolicy(torch.nn.Module):
    """Two trainable scalars (and a frozen one) fit to the first action, with SmolVLA's forward signature.
    `noisy` adds a fresh random draw to the training loss, as flow matching does."""

    def __init__(self, h):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(()))
        self.b = torch.nn.Parameter(torch.zeros(()))
        self.frozen = torch.nn.Parameter(torch.ones(()), requires_grad=False)
        self.config = SimpleNamespace(chunk_size=D.CHUNK, max_action_dim=7)
        self.h = h

    def forward(self, batch, noise=None, time=None):
        x, y = batch["observation.state"][:, 0], batch["action"][:, 0, 0]
        loss = ((self.w * x + self.b - y) ** 2).mean()
        if noise is None:  # a training step (validation passes its own fixed noise)
            if self.h.noisy:
                loss = loss + torch.randn(()) * (self.w + self.b)
            if self.h.hook:
                self.h.hook()
        return loss, {}

    def save_pretrained(self, path):
        path.mkdir(parents=True)
        torch.save(self.state_dict(), path / "model.safetensors")


@pytest.fixture
def harness(tmp_path, monkeypatch):
    """h.run(out, *overrides, args=[...]) runs train.main() in-process and returns its exit code
    ("returned" if it returned without SystemExit)."""
    renders = write_renders(tmp_path / "renders")
    base = tmp_path / "base"
    base.mkdir()
    for f in ("policy_preprocessor.json", "policy_postprocessor.json", "model.safetensors"):
        (base / f).write_text("{}")
    sweep = types.ModuleType("atlas.sweep")  # the real one imports lerobot and the simulator
    sweep.git_state = lambda repo: {"commit": "test"}
    sweep.machine_info = lambda: {}
    monkeypatch.setitem(sys.modules, "atlas.sweep", sweep)
    h = SimpleNamespace(noisy=False, hook=None, handlers={})
    monkeypatch.setattr(T.signal, "signal", lambda sig, fn: h.handlers.__setitem__(sig, fn))
    monkeypatch.setattr(T, "load_policy", lambda cfg: (TinyPolicy(h), None, lambda b: b))

    def run(out, *overrides, args=()):
        monkeypatch.setattr(sys, "argv", [
            "train", "--out", str(out), *args, "--set", f"renders={renders}", f"base_policy={base}",
            "device=cpu", "num_workers=0", "batch_size=2", "steps=6", "warmup=2", "log_every=2", "val_every=3",
            "save_every=4", "val_samples=4", *overrides])
        try:
            T.main()
            code = "returned"
        except SystemExit as e:
            code = e.code
        gc.collect()  # main leaves train.jsonl / val.jsonl open: let them close before they are read
        return code

    h.run = run
    return h


def ckpt(out: Path) -> dict:
    return torch.load(out / "ckpt" / "last.pt", weights_only=False)


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]



@pytest.mark.parametrize("grad_accum", [1, 2])
def test_resumed_run_ends_with_the_weights_of_an_uninterrupted_one(harness, tmp_path, grad_accum):
    acc = f"grad_accum={grad_accum}"  # 16 training frames, batch 2: both runs cross an epoch boundary
    assert harness.run(tmp_path / "full", acc, args=["--no-export"]) == 0
    assert harness.run(tmp_path / "split", acc, args=["--no-export", "--max-steps", "3"]) == 0
    assert ckpt(tmp_path / "split")["step"] == 3
    assert harness.run(tmp_path / "split", acc, args=["--no-export"]) == 0
    a, b = ckpt(tmp_path / "full"), ckpt(tmp_path / "split")
    assert a["step"] == b["step"] == 6 and a["samples"] == b["samples"] == 6 * 2 * grad_accum
    assert set(b["trainable"]) == {"w", "b"}  # frozen tensors are not checkpointed
    assert all(torch.equal(a["trainable"][n], b["trainable"][n]) for n in a["trainable"])
    assert not list((tmp_path / "split" / "ckpt").glob("*.tmp"))
    assert len(json.loads((tmp_path / "split" / "config.json").read_text())["sessions"]) == 2


@pytest.mark.xfail(strict=True, reason="BUG: train.py:275-276 restore the RNG before train.py:296 builds the "
                   "DataLoader iterator, which draws its base seed from torch's RNG: the resumed run's random "
                   "stream is shifted by one draw (and on MPS the device generator is not saved at all)")
def test_resumed_run_continues_the_random_stream(harness, tmp_path):
    harness.noisy = True
    harness.run(tmp_path / "full", args=["--no-export"])
    harness.run(tmp_path / "split", args=["--no-export", "--max-steps", "3"])
    harness.run(tmp_path / "split", args=["--no-export"])
    a, b = ckpt(tmp_path / "full"), ckpt(tmp_path / "split")
    assert all(torch.equal(a["trainable"][n], b["trainable"][n]) for n in a["trainable"])


@pytest.mark.parametrize("how", ["stop_by", "sigterm"])
def test_stopping_early_saves_exports_an_incomplete_policy_then_resumes(harness, tmp_path, monkeypatch, how):
    out = tmp_path / "run"
    if how == "stop_by":
        stop_by = "2030-01-01 00:00"
        deadline = time.mktime(time.strptime(stop_by, "%Y-%m-%d %H:%M"))
        clock = [deadline - 300 - 250]  # 300 s reserve (the default); each step takes 100 s: stop after 3
        monkeypatch.setattr(T.time, "time", lambda: clock[0])
        harness.hook = lambda: clock.__setitem__(0, clock[0] + 100)
        args = ["--stop-by", stop_by]
    else:
        n = []

        def hook():  # SIGTERM arrives during the third step: it finishes, then the run stops
            n.append(1)
            if len(n) == 3:
                harness.handlers[signal.SIGTERM](signal.SIGTERM, None)

        harness.hook, args = hook, []
    assert harness.run(out, args=args) == 3
    assert ckpt(out)["step"] == 3
    meta = json.loads((out / "policy" / "atlas_finetune.json").read_text())
    assert meta["step"] == 3 and meta["steps_planned"] == 6 and meta["complete"] is False
    assert (out / "policy" / "policy_preprocessor.json").exists()
    assert not [r for r in jsonl(out / "val.jsonl") if r.get("final")]

    harness.hook = None  # the next night, no stop
    assert harness.run(out) == 0
    meta = json.loads((out / "policy" / "atlas_finetune.json").read_text())
    assert meta["step"] == 6 and meta["complete"] is True
    assert [r["step"] for r in jsonl(out / "train.jsonl")] == [1, 2, 3, 4, 5, 6]  # no step lost or repeated
    val = jsonl(out / "val.jsonl")
    assert [r["step"] for r in val] == [0, 3, 6, 6] and val[-1]["final"]
    assert all({"stock", "slot1", "slot2"} <= set(r) for r in val)


def test_resume_refuses_a_different_config(harness, tmp_path):
    out = tmp_path / "run"
    assert harness.run(out, args=["--no-export", "--max-steps", "1"]) == 0
    code = harness.run(out, "lr=1.0e-4", args=["--no-export"])
    assert "different config" in str(code)
    assert len(json.loads((out / "config.json").read_text())["sessions"]) == 1
    assert harness.run(out, args=["--no-export"]) == 0  # same config (betas tuple vs JSON list): resumes
    assert ckpt(out)["step"] == 6


def test_finished_run_is_not_trained_again(harness, tmp_path):
    out = tmp_path / "run"
    assert harness.run(out) == 0
    before = (out / "train.jsonl").read_text(), ckpt(out)["step"]
    assert harness.run(out) == "returned"
    assert ((out / "train.jsonl").read_text(), ckpt(out)["step"]) == before


@pytest.mark.xfail(strict=True, reason="BUG: train.py:279-283 skip the export when policy/ exists, so a stale "
                   "export from an earlier stopped session is kept although the checkpoint has trained to the end")
def test_finished_run_replaces_a_stale_export(harness, tmp_path):
    out = tmp_path / "run"
    harness.run(out, args=["--max-steps", "3"])  # like a night stopped at stop-by: policy/ at step 3
    harness.run(out, args=["--no-export"])  # trains to the end, then dies before its export (e.g. disk full)
    harness.run(out)  # the next 'resume'
    meta = json.loads((out / "policy" / "atlas_finetune.json").read_text())
    assert meta["step"] == 6 and meta["complete"] is True


@pytest.mark.xfail(strict=True, reason="BUG: train.py:281-282 export policy/ without atlas_finetune.json, which "
                   "scripts/finetune/overnight.sh:99 reads to tell a complete run from a stopped one")
def test_finished_run_exported_late_is_labelled_complete(harness, tmp_path):
    out = tmp_path / "run"
    harness.run(out, args=["--no-export"])  # trained to the end, no export yet
    harness.run(out)
    assert (out / "policy" / "model.safetensors").exists()
    assert json.loads((out / "policy" / "atlas_finetune.json").read_text())["complete"] is True


@pytest.mark.xfail(strict=True, reason="BUG: train.py:341 divides by log_every at the first interval log of a "
                   "session, though only log_every - 3 steps (or fewer, after a resume) passed since the last log")
def test_logged_seconds_per_step_is_per_step(harness, tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(T.time, "perf_counter", lambda: clock[0])
    harness.hook = lambda: clock.__setitem__(0, clock[0] + 1.0)  # every training step takes 1 s
    harness.run(tmp_path / "run", "steps=10", "log_every=5", "val_every=100", "save_every=100", args=["--no-export"])
    recs = jsonl(tmp_path / "run" / "train.jsonl")
    assert [r["step"] for r in recs] == [1, 2, 3, 5, 10]
    assert [r["s_per_step"] for r in recs] == [1.0] * 5  # today: [1, 1, 1, 0.4, 1]


# --- demos.py, with a fake h5py ---------------------------------------------------------------------------
class FakeH5:
    """Just enough of h5py.File for extract_file: f["data"] with .attrs and demo_<i>/{states, actions}."""
    files: dict = {}

    def __init__(self, path, mode):
        self.data = FakeH5.files[Path(path).name]

    def __enter__(self):
        return {"data": self.data}

    def __exit__(self, *exc):
        return False


class Group(dict):
    def __init__(self, items, attrs):
        super().__init__(items)
        self.attrs = attrs


def fake_hdf5(folder: Path, name: str, n_demos: int, language: str = "do it") -> Path:
    """Demo i: 6 raw steps, a leading and trailing no-ops around 1 + i % 3 moves; states[t, 0] = 100 i + t."""
    demos = {}
    for i in range(n_demos):
        a = np.zeros((6, 7), np.float32)
        a[:, -1] = -1
        a[1:2 + i % 3, 0] = 0.01 * (i + 1)
        s = 100.0 * i + np.arange(6, dtype=float)[:, None] * np.ones((1, 4))
        demos[f"demo_{i}"] = {"states": s, "actions": a}
    FakeH5.files[f"{name}_demo.hdf5"] = Group(demos, {"problem_info": json.dumps({"language_instruction": language})})
    path = folder / f"{name}_demo.hdf5"
    path.write_bytes(b"")
    return path


@pytest.fixture
def fake_h5py(monkeypatch):
    monkeypatch.setitem(sys.modules, "h5py", SimpleNamespace(File=FakeH5))
    monkeypatch.setattr(FakeH5, "files", {})


def test_extract_file_orders_demos_numerically_and_keeps_states_with_their_actions(tmp_path, fake_h5py):
    d = DM.extract_file(fake_hdf5(tmp_path, "pick_up_the_bowl", 11, "pick up the bowl"))
    assert d["task_name"] == "pick_up_the_bowl" and d["language"] == "pick up the bowl"
    assert list(d["demo_keys"]) == [f"demo_{j}" for j in range(11)]  # demo_10 last, not after demo_1
    assert d["lengths_raw"].tolist() == [6] * 11
    assert d["lengths"].tolist() == [1 + j % 3 for j in range(11)]
    assert d["offsets"][0] == 0 and d["offsets"][-1] == len(d["states"]) == len(d["actions"])
    for j in range(11):
        lo, hi = d["offsets"][j], d["offsets"][j + 1]
        assert d["states"][lo:hi, 0].tolist() == [100 * j + t for t in range(1, 2 + j % 3)]
        assert np.allclose(d["actions"][lo:hi, 0], 0.01 * (j + 1))


def run_demos(monkeypatch, src: Path, out: Path) -> None:
    monkeypatch.setattr(sys, "argv", ["demos", str(src), str(out)])
    DM.main()


def test_extraction_writes_one_npz_per_task_and_skips_finished_ones(tmp_path, fake_h5py, monkeypatch):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    fake_hdf5(src, "task_a", 2)
    fake_hdf5(src, "task_b", 3)
    run_demos(monkeypatch, src, out)
    assert sorted(p.name for p in out.iterdir()) == ["extract_summary.json", "task_a.npz", "task_b.npz"]
    z = np.load(out / "task_b.npz")
    assert str(z["task_name"]) == "task_b" and z["lengths"].tolist() == [1, 2, 3]
    assert json.loads((out / "extract_summary.json").read_text())["task_b"] == \
        {"demos": 3, "steps_kept": 6, "steps_raw": 18}
    FakeH5.files.clear()  # a second run must not read any HDF5 file again
    run_demos(monkeypatch, src, out)


@pytest.mark.xfail(strict=True, reason="BUG: demos.py:76-90 build the summary from this session's tasks only, "
                   "so after an interrupted extraction extract_summary.json leaves out the tasks done earlier")
def test_resumed_extraction_summary_covers_every_task(tmp_path, fake_h5py, monkeypatch):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    fake_hdf5(src, "task_a", 2)
    (src / "task_b_demo.hdf5").write_bytes(b"")  # unreadable for now: the first run dies after task_a
    with pytest.raises(KeyError):
        run_demos(monkeypatch, src, out)
    fake_hdf5(src, "task_b", 3)
    run_demos(monkeypatch, src, out)
    assert set(json.loads((out / "extract_summary.json").read_text())) == {"task_a", "task_b"}


# --- render.py, with a fake env -----------------------------------------------------------------------------
@pytest.fixture
def R(monkeypatch):
    pytest.importorskip("lerobot")
    pytest.importorskip("libero")
    try:
        from atlas.finetune import render
    except FileNotFoundError as e:  # LIBERO assets not downloaded
        pytest.skip(str(e))
    monkeypatch.setattr(render, "set_camera", lambda env, deg: env.cameras.append(float(deg)))
    monkeypatch.setattr(render, "observe", lambda env, state: env.observe(state))
    return render


class FakeEnv:
    """What render.py reads from SceneLiberoEnv. The agentview frame is the flat grey 100 + angle + t, the wrist
    frame 10 + 5 t (t = state[1]); a state passes LIBERO's success check when state[0] >= 50."""

    def __init__(self, nq=10):
        self.cameras, self.cur, self.closed = [], None, False
        self.task_description = "pick it"
        self._env = SimpleNamespace(
            sim=SimpleNamespace(get_state=lambda: SimpleNamespace(flatten=lambda: np.zeros(nq))),
            check_success=lambda: self.cur[0] >= 50, env=type("LiberoEnvStandIn", (), {})())

    def observe(self, state):
        self.cur = state
        angle, t = (self.cameras or [0.0])[-1], int(state[1])
        return {"observation.images.image": np.full((8, 8, 3), round(100 + angle + t), np.uint8),
                "observation.images.image2": np.full((8, 8, 3), 10 + 5 * t, np.uint8),
                "observation.state": state[:8].astype(np.float32)}

    def close(self):
        self.closed = True


def test_render_demo_layout(R):
    env = FakeEnv()
    states = np.zeros((4, 10))
    states[:, 1] = range(4)
    states[:, 0] = [0, 60, 70, 0]  # passes the success check mid-demo, not in the last state
    angles = np.array([0.0, -20.0, 20.0])
    blob, r = R.render_demo(env, states, angles)
    assert r["index"].shape == (4, 4, 2)  # stream 0 wrist, 1 + k agentview slot k

    def grey(stream, t):
        off, n = r["index"][stream, t]
        return decode(blob[off:off + n]).mean()

    for t in range(4):
        assert abs(grey(0, t) - (10 + 5 * t)) < 2
        for k, a in enumerate(angles):
            assert abs(grey(1 + k, t) - (100 + a + t)) < 2
    spans = sorted(map(tuple, r["index"].reshape(-1, 2)))  # the frames tile the blob: no gap, no overlap
    assert spans[0][0] == 0 and sum(n for _, n in spans) == len(blob)
    assert all(o1 + n1 == o2 for (o1, n1), (o2, _) in zip(spans, spans[1:]))
    assert np.array_equal(r["state"], states[:, :8].astype(np.float32))
    assert r["success_reached"] and not r["replay_success"]
    assert env.cameras == [0.0, -20.0, 20.0, 0.0]  # back at the stock camera
    with pytest.raises(ValueError):
        R.render_demo(env, np.zeros((2, 9)), angles)  # a state from another env layout


def test_render_task_output_feeds_the_dataset_and_resumes(R, tmp_path, monkeypatch):
    lengths = np.array([3, 4, 2])
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    states = np.zeros((lengths.sum(), 10))
    states[:, 1] = np.concatenate([np.arange(n) for n in lengths])
    states[:, 2] = np.arange(lengths.sum())
    actions = np.arange(lengths.sum() * 7, dtype=np.float32).reshape(-1, 7)
    npz = tmp_path / "task_x.npz"
    np.savez(npz, task_name="task_x", lengths=lengths, offsets=offsets, states=states, actions=actions)
    monkeypatch.setattr(R, "make_env", lambda task, suite="libero_spatial": FakeEnv())
    name = ["task_x"]
    monkeypatch.setattr(R.L, "_get_suite", lambda suite: SimpleNamespace(
        get_task=lambda t: SimpleNamespace(name=name[0])))
    out = tmp_path / "renders" / "task0"
    render = lambda **kw: R.render_task(npz, out, task=0, slots=2, max_deg=35.0, seed=0, **kw)  # noqa: E731

    assert render()["rendered"] == 3
    info = json.loads((out / "task.json").read_text())
    assert (info["demos"], info["slots"], info["max_deg"]) == (3, 2, 35.0)
    z = np.load(out / "demo001.npz")
    assert np.array_equal(z["angles"], R.slot_angles(0, 0, 1, 2, 35.0))
    assert np.array_equal(z["action"], actions[3:7])
    item = D.RenderedDemos(out.parent, "train", "render", fixed_slot=2)[3]  # demo 1, step 0, slot 2
    assert item["angle"] == z["angles"][2] and torch.equal(item["action"][0], torch.from_numpy(actions[3]))
    assert item["observation.state"][2] == 3  # the state rendered for demo 1's first step
    assert abs(item["observation.images.image"].float().mean() - (100 + z["angles"][2])) < 2

    (out / "demo001.npz").unlink()  # resume: only the demo without its .npz is rendered again
    assert render()["rendered"] == 1
    (out / "demo002.npz").unlink()  # past the deadline no new demo starts
    assert render(deadline=time.time() - 1)["rendered"] == 0 and not (out / "demo002.npz").exists()

    name[0] = "another_task"  # the NPZ is for a different task than the suite's task 0
    other = tmp_path / "other" / "task0"
    with pytest.raises(ValueError, match="another_task"):
        R.render_task(npz, other, task=0, slots=2, max_deg=35.0, seed=0)
    assert not other.exists()


def test_render_main_exits_3_at_stop_by(R, tmp_path, monkeypatch):
    done = []
    monkeypatch.setattr(R.L, "_get_suite", lambda suite: SimpleNamespace(
        get_task=lambda t: SimpleNamespace(name=f"t{t}")))
    monkeypatch.setattr(R, "render_task", lambda *a: done.append(a[2]) or {"rendered": 0})
    monkeypatch.setattr(sys, "argv", ["render", str(tmp_path), str(tmp_path / "out"), "--tasks", "0", "1", "2",
                                      "--stop-by", str(time.time() - 1)])
    with pytest.raises(SystemExit) as e:
        R.main()
    assert e.value.code == 3 and done == [0]  # what overnight.sh reads as "resume another night"
    monkeypatch.setattr(sys, "argv", sys.argv[:-2])
    R.main()
    assert done == [0, 0, 1, 2]
