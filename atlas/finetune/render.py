"""Re-render LIBERO demos with the policy's camera orbited: the training data for camera-pose augmentation.

For every demo (demos.py: MuJoCo state + action per kept step) and every camera slot, each step's state is
loaded into the same env the atlas evaluates in (atlas.integration.SceneLiberoEnv, lerobot's LiberoEnv) and
the observation is formatted by lerobot's own `canonical_observation`, so a frame shows what the policy would
be given in that state at that camera angle (180-degree flip, 8-D state and all), except that it is 256x256 and
stored as JPEG, while the sweep evaluates on uncompressed 360x360 renders; the policy resizes both to 512x512. The
camera is moved by the atlas's own `apply_camera` (the `camera` factor), so training and evaluation use the
same definition of "orbit by theta degrees".

Slot 0 is the stock camera (0 degrees). Slots 1..K are drawn stratified from [-max, +max]: one angle in each
of K equal bins, from a generator seeded by (seed, task, demo), so a re-run renders the same angles. The
wrist camera and the robot state do not depend on the third-person camera, so they are stored once.

Output, per task, under OUT/task<id>/ (one pair of files per demo, written atomically, so a stopped render
resumes at the next missing demo):
  demo<j>.bin   JPEG bytes of every frame (quality 95), wrist and agentview slots back to back
  demo<j>.npz   index (S, T, 2) offset/length into the .bin per stream (0 = wrist, 1 + k = agentview slot k),
                state (T, 8), action (T, 7), angles (K + 1,), success_reached (some replayed state passes
                LIBERO's success check), replay_success (the last one does), task, language
  task.json     task id, name, instruction, number of demos, settings

  python -m atlas.finetune.render DEMOS_DIR OUT_DIR [--tasks 0 1 ...] [--slots 3] [--max-deg 35] [--max-demos N]
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np

import atlas.paths as P

P.point_libero_at_assets()

from lerobot.sim.integrations import libero as L  # noqa: E402

from atlas import factors  # noqa: E402
from atlas.integration import SceneLiberoEnv  # noqa: E402
from atlas.finetune.jpeg import QUALITY as JPEG_QUALITY, encode as jpeg  # noqa: E402

SIZE = 256  # the resolution of the LIBERO data the checkpoint was fine-tuned on
CAMERAS = "agentview_image,robot0_eye_in_hand_image"


def slot_angles(seed: int, task: int, demo: int, k: int, max_deg: float) -> np.ndarray:
    """[0, a_1..a_k]: a_i uniform in the i-th of k equal bins of [-max_deg, max_deg]."""
    rng = np.random.default_rng([seed, task, demo])
    edges = np.linspace(-max_deg, max_deg, k + 1)
    return np.concatenate([[0.0], rng.uniform(edges[:-1], edges[1:])]).round(3)


def make_env(task: int, suite: str = "libero_spatial") -> SceneLiberoEnv:
    env = SceneLiberoEnv(
        task_suite=L._get_suite(suite), task_id=task, task_suite_name=suite,
        camera_name=L.parse_camera_names(CAMERAS), init_states=True, episode_length=None, episode_index=0,
        n_envs=1, control_mode="relative", camera_name_mapping=None, is_libero_plus=False,
        obs_type="pixels_agent_pos", render_mode="rgb_array", observation_height=SIZE, observation_width=SIZE,
    )
    env.reset(seed=0)
    return env


def set_camera(env: SceneLiberoEnv, degrees: float) -> None:
    """Put the agentview camera at the stock pose orbited by `degrees` (atlas.factors.apply_camera)."""
    import mujoco

    rs = env._env.env
    m = env.atlas_model()
    c = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, factors.CAMERA_NAME)
    if not hasattr(env, "_stock_cam"):
        env._stock_cam = (m.cam_pos[c].copy(), m.cam_quat[c].copy())
    m.cam_pos[c], m.cam_quat[c] = env._stock_cam
    factors.apply_camera(rs, degrees)


def observe(env: SceneLiberoEnv, state: np.ndarray) -> dict[str, np.ndarray]:
    """The policy's observation (lerobot keys) in this MuJoCo state, at the current camera pose."""
    raw = env._env.regenerate_obs_from_state(state)
    return L.canonical_observation(env._format_raw_obs(raw))


def render_demo(env, states: np.ndarray, angles: np.ndarray) -> tuple[bytes, dict]:
    T = len(states)
    nsim = env._env.sim.get_state().flatten().shape[0]
    if states.shape[1] != nsim:
        raise ValueError(f"demo state has {states.shape[1]} values, this env's MuJoCo state has {nsim}")
    blob = bytearray()
    index = np.zeros((1 + len(angles), T, 2), np.int64)
    state8 = np.zeros((T, 8), np.float32)
    reached = False

    def put(stream: int, t: int, img: np.ndarray) -> None:
        b = jpeg(img)
        index[stream, t] = (len(blob), len(b))
        blob.extend(b)

    for k, deg in enumerate(angles):
        set_camera(env, float(deg))
        for t, s in enumerate(states):
            obs = observe(env, s)
            put(1 + k, t, obs["observation.images.image"])
            if k == 0:
                put(0, t, obs["observation.images.image2"])
                state8[t] = obs["observation.state"]
                reached = reached or bool(env._env.check_success())
    success = bool(env._env.check_success())  # the last state (the check can flicker as contacts settle)
    set_camera(env, 0.0)
    return bytes(blob), {"index": index, "state": state8, "replay_success": success, "success_reached": reached}


def render_task(demos_npz: Path, out: Path, task: int, slots: int, max_deg: float, seed: int,
                max_demos: int | None = None, suite: str = "libero_spatial", deadline: float | None = None) -> dict:
    d = np.load(demos_npz)
    env = make_env(task, suite)
    name = env._env.env.__class__.__name__
    want = str(d["task_name"])
    have = L._get_suite(suite).get_task(task).name
    if want != have:
        raise ValueError(f"{demos_npz.name} is task {want!r}, but {suite} task {task} is {have!r}")
    out.mkdir(parents=True, exist_ok=True)
    n = len(d["lengths"]) if max_demos is None else min(max_demos, len(d["lengths"]))
    info = {"task": task, "task_name": have, "language": env.task_description, "demos": n, "slots": slots,
            "max_deg": max_deg, "seed": seed, "size": SIZE, "jpeg_quality": JPEG_QUALITY, "env": name}
    old = json.loads((out / "task.json").read_text()) if (out / "task.json").exists() else info
    changed = [f"{k}: {old.get(k)!r} -> {info[k]!r}" for k in info if k != "demos" and old.get(k) != info[k]]
    if changed:
        raise SystemExit(f"{out} holds demos rendered with other settings ({'; '.join(changed)}); use another folder")
    (out / "task.json").write_text(json.dumps(info, indent=2) + "\n")
    timings = []
    for j in range(n):
        idx_path = out / f"demo{j:03d}.npz"
        if idx_path.exists():
            continue
        if deadline and time.time() > deadline:
            break
        lo, hi = d["offsets"][j], d["offsets"][j + 1]
        angles = slot_angles(seed, task, j, slots, max_deg)
        t0 = time.perf_counter()
        blob, r = render_demo(env, d["states"][lo:hi], angles)
        (out / f"demo{j:03d}.bin").write_bytes(blob)
        tmp = out / f"demo{j:03d}.tmp.npz"
        np.savez(tmp, index=r["index"], state=r["state"], action=d["actions"][lo:hi], angles=angles,
                 replay_success=r["replay_success"], success_reached=r["success_reached"], task=task, language=env.task_description)
        tmp.rename(idx_path)  # the .npz marks the demo complete
        dt = time.perf_counter() - t0
        timings.append(dt / (hi - lo) / (1 + slots))
        print(f"task {task} demo {j}: {hi - lo} steps x {1 + slots} slots, {dt:.1f} s "
              f"({1000 * timings[-1]:.1f} ms/frame), success reached {r['success_reached']} (last state {r['replay_success']})", flush=True)
    env.close()
    return {"rendered": len(timings), "ms_per_frame_median": 1000 * float(np.median(timings)) if timings else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("demos", type=Path, help="folder of demos.py NPZs")
    ap.add_argument("out", type=Path)
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--slots", type=int, default=3, help="rotated slots per demo, besides the stock one")
    ap.add_argument("--max-deg", type=float, default=35.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-demos", type=int, default=None, help="only the first N demos of each task (smoke tests)")
    ap.add_argument("--stop-by", type=float, default=None, help="Unix time: start no new demo after it")
    a = ap.parse_args()
    suite = L._get_suite(a.suite)
    for t in a.tasks:
        name = suite.get_task(t).name
        r = render_task(a.demos / f"{name}.npz", a.out / f"task{t}", t, a.slots, a.max_deg, a.seed, a.max_demos,
                        a.suite, a.stop_by)
        if a.stop_by and time.time() > a.stop_by:
            print("stop-by reached; run again to resume", flush=True)
            raise SystemExit(3)
        print(f"task {t}: {r}", flush=True)


if __name__ == "__main__":
    main()
