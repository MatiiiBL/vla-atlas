"""Run a one-factor sweep: every level x every initial state, recorded for replay.

The policy, its processors and the rollout loop are lerobot's own, set up the
way `lerobot-eval` sets them up (see `load_policy`); only the env differs
(atlas/integration.py). Per episode this writes, under RUN_DIR/episodes/<id>/:

  meta.json      settings, outcome, actions, timings
  poses.npy      float32 (T+1, nbody, 7): each body's world position + quaternion (w,x,y,z),
                 at reset and after every step
  agentview.mp4  the policy's third-person camera, the frames it was given

and RUN_DIR/scene/ (atlas/export_scene.py) once per run.
"""
from __future__ import annotations

import json
import platform
import subprocess
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path

import numpy as np

from atlas import integration
from atlas.export_scene import export_scene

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
    policy_path: str = ""
    device: str = "mps"
    n_action_steps: int | None = None  # None: the checkpoint's own value
    observation_size: int = 360  # LiberoEnvConfig's default, what lerobot-eval feeds the policy
    max_steps: int | None = None  # None: lerobot's per-suite limit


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


def git_state(repo: Path) -> dict[str, str | bool]:
    rev = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True)
    return {"commit": rev.stdout.strip(), "dirty": bool(dirty.stdout.strip())}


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


def run_episode(cfg, level, init_state, repeat, policy, pre, post, env_pre, env_post, run_dir: Path,
                export_scene_once: bool) -> dict:
    episode_id = f"{cfg.factor}-{level:g}_init{init_state:02d}_r{repeat}"
    ep_dir = run_dir / "episodes" / episode_id
    ep_dir.mkdir(parents=True, exist_ok=True)
    seed = cfg.seed_base + init_state  # same seed at every level: paired across levels

    vec = make_vector_env(cfg, level, init_state)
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
    if export_scene_once:
        export_scene(inner.atlas_model(), run_dir / "scene")
    instruction = inner.task_description
    factor_info = inner.factor_info
    init_used = inner.atlas_init_state_id()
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
        "episode_id": episode_id,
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
    (ep_dir / "meta.json").write_text(json.dumps(meta))
    return {k: v for k, v in meta.items() if k != "actions"}


def run_sweep(cfg: SweepConfig, run_dir: Path, repo: Path) -> list[dict]:
    run_dir.mkdir(parents=True, exist_ok=True)
    env_cfg = LiberoEnvConfig(task=cfg.suite, task_ids=[cfg.task_id],
                              observation_height=cfg.observation_size, observation_width=cfg.observation_size)
    policy, policy_cfg, pre, post, env_pre, env_post = load_policy(cfg, env_cfg)
    header = {
        "config": asdict(cfg),
        "policy": {"type": policy_cfg.type, "n_action_steps": policy_cfg.n_action_steps,
                   "chunk_size": policy_cfg.chunk_size, "num_steps": getattr(policy_cfg, "num_steps", None)},
        "machine": machine_info(),
        "versions": _versions(),
        "git": git_state(repo),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (run_dir / "run.json").write_text(json.dumps(header, indent=2))
    results = []
    first = True
    with open(run_dir / "episodes.jsonl", "a") as log:
        for init_state in cfg.init_states:
            for level in cfg.levels:
                for r in range(cfg.repeats):
                    res = run_episode(cfg, level, init_state, r, policy, pre, post, env_pre, env_post,
                                      run_dir, export_scene_once=first)
                    first = False
                    results.append(res)
                    log.write(json.dumps(res) + "\n")
                    log.flush()
                    print(f"[{len(results)}] {res['episode_id']}: success={res['success']} "
                          f"steps={res['n_steps']} wall={res['wall_s']}s policy={res['policy_ms_median']}ms",
                          flush=True)
    return results
