"""Run a one-factor sweep: every level x every initial state, recorded for replay.

The policy, its processors and the rollout loop are lerobot's own, set up the
way `lerobot-eval` sets them up (see `load_policy`); only the env differs
(atlas/integration.py). Per episode this writes, under RUN_DIR/episodes/<id>/:

  meta.json      settings, outcome, actions, timings
  poses.npy      float32 (T+1, nbody, 7): each body's world position + quaternion (w,x,y,z),
                 at reset and after every step
  agentview.mp4  the policy's third-person camera, the frames it was given

and RUN_DIR/scene/ (atlas/export_scene.py) once per run.

Order and seeds: repeat (seed) outermost, then initial state, then level, so a
sweep stopped early still holds complete paired blocks. Repeat r of initial
state i uses seed seed_base + i + 1000 r at every level (r = 0 gives the seeds
of the first slice). A run can be resumed: episodes already in episodes.jsonl
are skipped, and every (re)start is recorded in run.json's "sessions".
"""
from __future__ import annotations

import json
import os
import platform
import resource
import subprocess
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path

import numpy as np

from atlas import integration

integration.register()

import torch  # noqa: E402
from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.envs.configs import LiberoEnvConfig  # noqa: E402
from lerobot.envs.factory import make_env_pre_post_processors  # noqa: E402
from lerobot.policies import make_policy, make_pre_post_processors  # noqa: E402
from lerobot.scripts.lerobot_eval import rollout  # noqa: E402
from lerobot.sim.config import SimConfig  # noqa: E402
from lerobot.sim.local_vector_env import LocalVectorEnv  # noqa: E402
from lerobot.utils.random_utils import set_seed  # noqa: E402


@dataclass
class SweepConfig:
    run_id: str
    suite: str = "libero_spatial"
    task_id: int = 0
    factor: str = "lighting"
    levels: list[float] = field(default_factory=lambda: [1.0])
    init_states: list[int] = field(default_factory=lambda: [0])
    repeats: int = 1
    seed_base: int = 1000
    repeat_seed_stride: int = 1000  # seed = seed_base + init_state + stride * repeat
    policy_path: str = ""
    device: str = "mps"
    n_action_steps: int | None = None  # None: the checkpoint's own value
    observation_size: int = 360  # LiberoEnvConfig's default, what lerobot-eval feeds the policy
    max_steps: int | None = None  # None: lerobot's per-suite limit
    # Safety shield runs only (factor integration.SHIELD_FACTOR): atlas.safety.sim.ShieldSettings fields, e.g.
    # {"mode": "shield", "margin": 0.02, "gamma": 0.2, "fit": "sphere"}; levels = extrinsic error (degrees).
    # None (every other run) leaves run.json's config exactly as before this field existed.
    shield: dict | None = None
    # Added in-path obstacle (atlas/safety/obstacle.py): None = stock scene; "inpath" = one fixed box on the
    # target -> place line. None is dropped from the resume check like `shield`.
    obstacle: str | None = None


def config_key(config: dict) -> dict:
    """A stored or given config for the resume check: `shield` / `obstacle` None count as absent, so runs
    recorded before those fields existed still resume."""
    d = dict(config)
    for k in ("shield", "obstacle"):
        if d.get(k) is None:
            d.pop(k, None)
    return d


def _versions() -> dict[str, str]:
    out = {}
    for pkg in ("lerobot", "torch", "transformers", "mujoco", "robosuite", "hf-libero", "numpy"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "missing"
    return out


def machine_info() -> dict[str, str]:
    def sh(*cmd: str) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""

    return {
        "model": sh("sysctl", "-n", "hw.model"),
        "chip": sh("sysctl", "-n", "machdep.cpu.brand_string"),
        "memory_gb": str(round(int(sh("sysctl", "-n", "hw.memsize") or 0) / 2**30)),
        "os": f"macOS {platform.mac_ver()[0]}",
        "python": platform.python_version(),
    }


CODE_PATHS = ("atlas", "scripts", "pyproject.toml", "viewer/tools")  # what decides an episode's outcome


def git_state(repo: Path) -> dict[str, str | bool | list]:
    """HEAD, and whether the tree has uncommitted changes: anywhere ("dirty"), and in the code that runs
    episodes ("dirty_code"; docs, results and viewer data do not change outcomes). "commit" is empty when repo is not
    the top of a git checkout: unpacked inside another one, HEAD would be the other project's."""
    top = subprocess.run(["git", "-C", str(repo), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    rev = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    own = bool(top.stdout.strip()) and os.path.samefile(top.stdout.strip(), repo)
    # -z: paths are not quoted, and a rename or copy is "XY new\0old\0" (both paths count as changed)
    status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "-z"], capture_output=True, text=True)
    changed, entries = [], iter(status.stdout.split("\0"))
    for e in entries:
        if e:
            changed.append(e[3:])
            if "R" in e[:2] or "C" in e[:2]:  # either column: " R" is an intent-to-add rename
                changed.append(next(entries))
    code = [f for f in changed if any(f == c or f.startswith(c + "/") for c in CODE_PATHS)]
    return {"commit": rev.stdout.strip() if own else "", "dirty": bool(changed), "dirty_code": bool(code), "changed": changed}


def load_policy(cfg: SweepConfig, env_cfg: LiberoEnvConfig):
    """Policy + processors, as lerobot-eval's eval_main builds them."""
    policy_cfg = PreTrainedConfig.from_pretrained(cfg.policy_path)
    policy_cfg.pretrained_path = Path(cfg.policy_path)
    policy_cfg.device = cfg.device
    if cfg.n_action_steps is not None:
        policy_cfg.n_action_steps = cfg.n_action_steps
    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=policy_cfg.pretrained_path,
        preprocessor_overrides={
            "device_processor": {"device": str(policy.config.device)},
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
    return policy, policy_cfg, pre, post, env_pre, env_post


def make_vector_env(cfg: SweepConfig, level: float, init_state: int) -> LocalVectorEnv:
    settings = {
        "type": integration.NAME,
        "task": cfg.suite,
        "kwargs": {
            "gym_kwargs": {
                "obs_type": "pixels_agent_pos",
                "render_mode": "rgb_array",
                "observation_height": cfg.observation_size,
                "observation_width": cfg.observation_size,
                "control_freq": 20,
                "hard_reset": True,
            },
            "camera_name": "agentview_image,robot0_eye_in_hand_image",
            "init_states": True,
            "control_mode": "relative",
            "episode_length": cfg.max_steps,
            "task_id": cfg.task_id,
            "first_init_state": init_state,
            "factor": cfg.factor,
            "level": level,
        },
    }
    if cfg.shield is not None:
        settings["kwargs"]["shield"] = dict(cfg.shield)
    if cfg.obstacle is not None:
        settings["kwargs"]["obstacle"] = cfg.obstacle
    return LocalVectorEnv(SimConfig.resolve(settings), num_envs=1, task_group=cfg.suite, task_id=cfg.task_id)


def write_mp4(frames: list[np.ndarray], path: Path, fps: int = 20) -> None:
    h, w, _ = frames[0].shape
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26",
         "-preset", "medium", "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {path}")


def episode_seed(cfg: SweepConfig, init_state: int, repeat: int) -> int:
    return cfg.seed_base + init_state + cfg.repeat_seed_stride * repeat


def episode_id(cfg: SweepConfig, level: float, init_state: int, repeat: int) -> str:
    return f"{cfg.factor}-{level:g}_init{init_state:02d}_r{repeat}"


def plan(cfg: SweepConfig) -> list[tuple[float, int, int]]:
    """(level, init_state, repeat) in run order: seed-major, then initial state, then level."""
    return [(lv, i, r) for r in range(cfg.repeats) for i in cfg.init_states for lv in cfg.levels]


def run_episode(cfg, level, init_state, repeat, policy, pre, post, env_pre, env_post, run_dir: Path,
                export_scene_once: bool) -> dict:
    ep_id = episode_id(cfg, level, init_state, repeat)
    ep_dir = run_dir / "episodes" / ep_id
    ep_dir.mkdir(parents=True, exist_ok=True)
    seed = episode_seed(cfg, init_state, repeat)  # same seed at every level: paired across levels

    vec = make_vector_env(cfg, level, init_state)
    if export_scene_once:
        vec._envs[0].export_stock_scene_to = run_dir / "scene"
    poses, frames, stamps = [], [], []

    def record(env):
        stamps.append(time.perf_counter())
        inner = env._envs[0]
        snap = inner.atlas_snapshot()
        poses.append(np.concatenate([snap["xpos"], snap["xquat"]], axis=1))
        frames.append(env.render()[0])

    policy_ms: list[float] = []
    original_select = policy.select_action

    def timed_select(*a, **k):
        t = time.perf_counter()
        out = original_select(*a, **k)
        if cfg.device == "mps":
            torch.mps.synchronize()
        policy_ms.append((time.perf_counter() - t) * 1000)
        return out

    policy.select_action = timed_select
    set_seed(seed)
    t0 = time.perf_counter()
    try:
        with torch.no_grad(), nullcontext():
            out = rollout(vec, policy, env_pre, env_post, pre, post, seeds=[seed], render_callback=record)
    finally:
        policy.select_action = original_select
    wall_s = time.perf_counter() - t0

    inner = vec._envs[0]
    instruction = inner.task_description
    factor_info = inner.factor_info
    init_used = inner.atlas_init_state_id()
    safety = getattr(inner, "safety", None)
    safety_log = safety.log if safety is not None and cfg.shield is not None else None
    vec.close()

    actions = out["action"][0].numpy()
    success_per_step = out["success"][0].numpy().astype(bool)
    success = bool(success_per_step.any())
    success_step = int(np.argmax(success_per_step)) + 1 if success else None
    n_steps = int(actions.shape[0])

    np.save(ep_dir / "poses.npy", np.stack(poses).astype(np.float32))
    write_mp4(frames, ep_dir / "agentview.mp4")
    step_ms = np.diff(np.array(stamps)) * 1000
    meta = {
        "episode_id": ep_id,
        "suite": cfg.suite,
        "task_id": cfg.task_id,
        "instruction": instruction,
        "factor": cfg.factor,
        "level": level,
        "factor_info": factor_info,
        "init_state": init_used,
        "repeat": repeat,
        "seed": seed,
        "success": success,
        "success_step": success_step,
        "n_steps": n_steps,
        "max_steps": int(vec.descriptor.max_episode_steps) if cfg.max_steps is None else cfg.max_steps,
        "wall_s": round(wall_s, 2),
        "policy_ms_median": round(float(np.median(policy_ms)), 1) if policy_ms else None,
        "step_ms_median": round(float(np.median(step_ms)), 1) if len(step_ms) else None,
        "n_policy_calls": len(policy_ms),
        "actions": np.round(actions, 4).tolist(),
        "action_names": ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"],
    }
    if safety_log is not None:
        from atlas.safety import pilot

        np.savez_compressed(ep_dir / "safety.npz", **pilot.log_arrays(safety_log))
        meta["safety"] = pilot.episode_safety(safety_log)
        meta["safety_mode"] = cfg.shield.get("mode", "shield")
    if cfg.obstacle is not None:
        meta["obstacle"] = cfg.obstacle
    (ep_dir / "meta.json").write_text(json.dumps(meta))
    return {k: v for k, v in meta.items() if k != "actions"}


class DeadlineReached(Exception):
    """run_sweep stopped before an episode that might not have finished by its deadline."""


def run_sweep(cfg: SweepConfig, run_dir: Path, repo: Path, resume: bool = False,
              deadline: float | None = None, reserve_s: float = 240.0, quant: str = "fp32") -> list[dict]:
    """deadline: a Unix time. No episode starts unless it would still have reserve_s seconds (a failed
    episode takes up to ~170 s here) before it; then this raises DeadlineReached, with every episode run so
    far recorded, and --resume continues the run later. Not part of the config, so it may change on resume.

    quant: a quantisation arm of atlas/quantize.py, applied to the policy right after loading. The default,
    fp32, leaves everything as it was before quantisation existed: the policy is not touched, atlas.quantize is
    not imported and run.json is written as before. Any other arm is recorded in run.json ("quant" and the
    "quantization" report); a resumed run must use the same arm. Kept out of SweepConfig so that fp32 run.json
    files, and resuming runs recorded before this option, stay exactly as they were."""
    ids = [episode_id(cfg, *p) for p in plan(cfg)]
    if len(set(ids)) != len(ids):  # e.g. --init-states 0 1 1: the copies would share a folder and count twice
        raise SystemExit(f"the plan has episodes more than once: {sorted({i for i in ids if ids.count(i) > 1})[:5]}; "
                         "give each level and initial state once")
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "episodes.jsonl"
    done, done_lines = {}, {}
    if log_path.exists():
        if not resume:
            raise SystemExit(f"{run_dir} already has episodes; pass --resume to continue it, or pick a new --run-id")
        for line in log_path.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                if (run_dir / "episodes" / e["episode_id"] / "meta.json").exists():
                    done[e["episode_id"]] = e
                    done_lines[e["episode_id"]] = line
    session = {"git": git_state(repo), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "skipped": len(done)}
    header_path = run_dir / "run.json"
    if header_path.exists():
        header = json.loads(header_path.read_text())
        if config_key(header["config"]) != config_key(asdict(cfg)):
            raise SystemExit(f"config differs from {header_path}; a resumed run must use the same settings:\n"
                             f"  stored: {header['config']}\n  given:  {asdict(cfg)}")
        if header.get("quant", "fp32") != quant:
            raise SystemExit(f"quantisation differs from {header_path}; a resumed run must use the same arm: "
                             f"stored {header.get('quant', 'fp32')}, given {quant}")
        header.setdefault("sessions", []).append(session)
    else:
        header = None
    env_cfg = LiberoEnvConfig(task=cfg.suite, task_ids=[cfg.task_id],
                              observation_height=cfg.observation_size, observation_width=cfg.observation_size)
    policy, policy_cfg, pre, post, env_pre, env_post = load_policy(cfg, env_cfg)
    quant_report = None
    if quant != "fp32":
        from atlas.quantize import quantize_policy

        quant_report = quantize_policy(policy, quant)
        print(f"{time.strftime('%H:%M:%S')} {cfg.run_id}: quantised the policy, arm {quant}: "
              f"{quant_report['quantised_modules']} layers", flush=True)
    if header is None:
        header = {
            "config": asdict(cfg),
            "policy": {"type": policy_cfg.type, "n_action_steps": policy_cfg.n_action_steps,
                       "chunk_size": policy_cfg.chunk_size, "num_steps": getattr(policy_cfg, "num_steps", None)},
            "machine": machine_info(),
            "versions": _versions(),
            "git": session["git"],
            "started": session["started"],
            "sessions": [session],
        }
        if quant_report is not None:
            header["quant"] = quant
            header["quantization"] = quant_report
    header_path.write_text(json.dumps(header, indent=2))

    todo = [(lv, i, r) for lv, i, r in plan(cfg) if episode_id(cfg, lv, i, r) not in done]
    total = len(plan(cfg))
    print(f"{time.strftime('%H:%M:%S')} {cfg.run_id}: {total} episodes planned, {len(done)} already done, "
          f"{len(todo)} to run", flush=True)
    results = list(done.values())
    walls = []
    t_session = time.perf_counter()
    # Episodes re-run because their meta.json is missing must not stay logged twice: keep only the done ones.
    kept = "".join(v + "\n" for v in done_lines.values())
    if log_path.exists() and log_path.read_text() != kept:
        tmp = log_path.with_name(log_path.name + ".tmp")
        tmp.write_text(kept)
        tmp.replace(log_path)
    with open(log_path, "a") as log:
        for level, init_state, r in todo:
            if deadline is not None and time.time() + reserve_s > deadline:
                msg = (f"{time.strftime('%H:%M:%S')} {cfg.run_id}: stopping before the deadline "
                       f"{time.strftime('%H:%M', time.localtime(deadline))} (reserve {reserve_s:.0f} s), "
                       f"{len(results)}/{total} episodes recorded; continue with --resume")
                print(msg, flush=True)
                raise DeadlineReached(msg)
            export = not (run_dir / "scene" / "scene.json").exists()
            res = run_episode(cfg, level, init_state, r, policy, pre, post, env_pre, env_post, run_dir,
                              export_scene_once=export)
            results.append(res)
            log.write(json.dumps(res) + "\n")
            log.flush()
            walls.append(res["wall_s"])
            left = total - len(results)
            eta_min = left * float(np.mean(walls)) / 60
            rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS
            print(f"{time.strftime('%H:%M:%S')} [{len(results)}/{total}] {res['episode_id']} seed={res['seed']}: "
                  f"success={res['success']} steps={res['n_steps']} wall={res['wall_s']}s "
                  f"policy={res['policy_ms_median']}ms | session {(time.perf_counter() - t_session) / 60:.1f} min, "
                  f"ETA {eta_min:.0f} min, peak RSS {rss_gb:.1f} GB", flush=True)
    print(f"{time.strftime('%H:%M:%S')} {cfg.run_id}: complete, {len(results)}/{total} episodes", flush=True)
    return results
