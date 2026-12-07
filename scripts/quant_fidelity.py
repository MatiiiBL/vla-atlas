"""How far each quantisation arm's actions move from fp32's, on recorded observations (a pilot, not a sweep).

  record   run the fp32 policy on LIBERO-Spatial task 0 at the stock scene and at shifted camera and lighting
           levels, keeping the observation batch the policy was given every --every steps -> frames.pt
  arm ARM  replay every recorded frame through one arm (atlas/quantize.py), with the same flow-matching noise
           per frame for every arm, so two arms differ only by the arm -> chunks/<ARM>.pt
  report   compare every arm's action chunks with fp32's -> results/quantization/fidelity.json
  all      record (unless frames.pt exists), each arm in its own process (memory is then per arm), report

  PYTHONPATH=. nice -n 15 .venv/bin/python scripts/quant_fidelity.py all --stop-by 21:30

Frames, chunks and logs live in ~/vla-atlas-data/quantization/fidelity/ (not git). Initial states 40-41 and
seeds 50000 + state are used by no sweep. The quantiser fits nothing to data (weight scales come from the
weights, activation scales from each input as it arrives), so every frame is held out.

Arms beyond the quantised ones: fp32 again in a fresh process (fp32-repeat: MPS determinism, must be 0),
fp32 with other noise (fp32-noise1: how far the actions move when only the sampler's noise changes, a yardstick
for the quantisation error), and fp32lin (the quantised layers' float32 code path without rounding).
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import atlas.paths as P  # noqa: E402

WORK = P.DATA / "quantization" / "fidelity"
RESULTS = REPO / "results" / "quantization"
NOISE_SEED = 777_000  # frame i uses noise seed NOISE_SEED + i (fp32-noise1: + 100000)
SEED_BASE = 50_000  # episode seed = SEED_BASE + initial state
CONDITIONS = (  # (group, factor, level, initial state)
    ("nominal", "lighting", 1.0, 40),
    ("nominal", "lighting", 1.0, 41),
    ("camera", "camera", 30.0, 40),
    ("camera", "camera", -30.0, 41),
    ("lighting", "lighting", 0.15, 40),
    ("lighting", "lighting", 1.6, 41),
)
ARMS = ("fp32", "fp32-repeat", "fp32-noise1", "fp32lin", "w8", "w4", "w8a8", "w4a8", "w4g32", "w8a8t", "w8a8p2")
OTHER_POLICY = "run_sweep.py|lerobot|atlas.finetune|atlas/finetune|quant_fidelity.py"


def _ancestors() -> set[int]:
    pids, pid = set(), os.getpid()
    while pid > 1 and pid not in pids:
        pids.add(pid)
        r = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True)
        try:
            pid = int(r.stdout.strip())
        except ValueError:
            break
    return pids


def other_policy_processes() -> list[str]:
    """Other Python processes that may hold a policy (this process and the `all` that started it excepted).
    Shells whose command line merely mentions these names (an editor's or agent's shell) are not counted."""
    out = subprocess.run(["pgrep", "-f", OTHER_POLICY], capture_output=True, text=True)
    mine = _ancestors()
    found = []
    for pid in (int(t) for t in out.stdout.split() if t.isdigit()):
        if pid in mine:
            continue
        cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout
        cmd = cmd.strip().splitlines()[0] if cmd.strip() else ""
        if "python" in cmd.split(" ")[0].lower():
            found.append(f"{pid} {cmd[:200]}")
    return found


def guard(stop_by: float | None, need_s: float) -> None:
    others = other_policy_processes()
    if others:
        raise SystemExit("another policy process is running; not starting:\n  " + "\n  ".join(others))
    if stop_by is not None and time.time() + need_s > stop_by:
        raise SystemExit(f"would not finish before --stop-by ({time.strftime('%H:%M', time.localtime(stop_by))})")


def deadline(s: str | None) -> float | None:
    if not s:
        return None
    when = s if " " in s else time.strftime("%Y-%m-%d ") + s
    return time.mktime(time.strptime(when, "%Y-%m-%d %H:%M"))


def provenance() -> dict:
    from atlas.sweep import _versions, git_state, machine_info

    return {"git": git_state(REPO), "machine": machine_info(), "versions": _versions()}


def load(policy_path: str, device: str):
    from lerobot.envs.configs import LiberoEnvConfig

    from atlas.sweep import SweepConfig, load_policy

    cfg = SweepConfig(run_id="quant-fidelity", policy_path=policy_path, device=device)
    env_cfg = LiberoEnvConfig(task=cfg.suite, task_ids=[cfg.task_id], observation_height=cfg.observation_size,
                              observation_width=cfg.observation_size)
    return cfg, load_policy(cfg, env_cfg)


def pack(batch: dict):
    """The policy's input batch on the CPU. Images are kept as uint8 when that round-trips bit-exactly."""
    import torch

    out, enc = {}, {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            v = v.detach().to("cpu").clone()
            if k.startswith("observation.images.") and v.dtype == torch.float32:
                u = torch.round(v * 255).clamp(0, 255).to(torch.uint8)
                if torch.equal(u.to(torch.float32) / 255, v):
                    v, enc[k] = u, "uint8/255"
            out[k] = v
        elif isinstance(v, (str, int, float, bool, list, tuple)) or v is None:
            out[k] = v
    return out, enc


def unpack(frame: dict, device: str) -> dict:
    import torch

    out = {}
    for k, v in frame["batch"].items():
        if isinstance(v, torch.Tensor):
            if frame["encoding"].get(k) == "uint8/255":
                v = v.to(torch.float32) / 255
            v = v.to(device)
        out[k] = v
    return out


def cmd_record(a) -> None:
    import torch
    from lerobot.scripts.lerobot_eval import rollout
    from lerobot.utils.random_utils import set_seed

    from atlas.sweep import make_vector_env

    guard(deadline(a.stop_by), 15 * 60)
    WORK.mkdir(parents=True, exist_ok=True)
    cfg, (policy, policy_cfg, pre, post, env_pre, env_post) = load(a.policy_path, a.device)
    frames, episodes = [], []
    for group, factor, level, init_state in CONDITIONS:
        c = replace(cfg, factor=factor, max_steps=a.max_steps)
        vec = make_vector_env(c, level, init_state)
        seed = SEED_BASE + init_state
        calls, kept = [0], [0]
        original = policy.select_action

        def capture(batch, *args, _g=group, _f=factor, _l=level, _i=init_state, _s=seed, **kw):
            if calls[0] % a.every == 0 and kept[0] < a.per_episode:
                b, enc = pack(batch)
                frames.append({"group": _g, "factor": _f, "level": _l, "init_state": _i, "seed": _s,
                               "step": calls[0], "batch": b, "encoding": enc})
                kept[0] += 1
            calls[0] += 1
            return original(batch, *args, **kw)

        policy.select_action = capture
        set_seed(seed)
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                out = rollout(vec, policy, env_pre, env_post, pre, post, seeds=[seed])
        finally:
            policy.select_action = original
        vec.close()
        success = bool(out["success"][0].numpy().any())
        episodes.append({"group": group, "factor": factor, "level": level, "init_state": init_state, "seed": seed,
                         "steps": calls[0], "frames": kept[0], "success": success,
                         "wall_s": round(time.perf_counter() - t0, 1)})
        print(f"{time.strftime('%H:%M:%S')} record {factor} {level:g} init {init_state}: {calls[0]} steps, "
              f"{kept[0]} frames, success={success}", flush=True)
    meta = {"conditions": CONDITIONS, "episodes": episodes, "every": a.every, "per_episode": a.per_episode,
            "max_steps": a.max_steps, "policy_path": a.policy_path, "device": a.device,
            "batch_keys": sorted(frames[0]["batch"]), "encoding": frames[0]["encoding"], **provenance()}
    torch.save({"meta": meta, "frames": frames}, WORK / "frames.pt")
    (WORK / "frames_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{len(frames)} frames -> {WORK / 'frames.pt'}", flush=True)


def cmd_arm(a) -> None:
    import torch

    from atlas.quantize import quantize_policy

    guard(deadline(a.stop_by), 5 * 60)
    arm = a.arm
    quant_arm = arm.split("-")[0]  # fp32-repeat / fp32-noise1 run fp32
    noise_offset = 100_000 if arm == "fp32-noise1" else 0
    data = torch.load(WORK / "frames.pt", weights_only=False)
    frames = data["frames"]
    if a.max_frames:
        frames = frames[:a.max_frames]
    t_load = time.perf_counter()
    cfg, (policy, policy_cfg, pre, post, env_pre, env_post) = load(data["meta"]["policy_path"], a.device)
    load_s = time.perf_counter() - t_load
    t_q = time.perf_counter()
    report = quantize_policy(policy, quant_arm)
    quant_s = time.perf_counter() - t_q
    mps = a.device == "mps"
    if mps:
        torch.mps.synchronize()
    mem = {"mps_current_mb": round(torch.mps.current_allocated_memory() / 2**20) if mps else None,
           "mps_driver_mb": round(torch.mps.driver_allocated_memory() / 2**20) if mps else None}
    chunk_shape = (1, policy_cfg.chunk_size, policy_cfg.max_action_dim)
    norm, env, ms = [], [], []
    for i, fr in enumerate(frames):
        g = torch.Generator().manual_seed(NOISE_SEED + noise_offset + i)
        noise = torch.randn(chunk_shape, generator=g, dtype=torch.float32)
        batch = unpack(fr, a.device)
        policy.reset()
        if mps:
            torch.mps.synchronize()
        t = time.perf_counter()
        with torch.inference_mode():
            chunk = policy.predict_action_chunk(batch, noise=noise)
        if mps:
            torch.mps.synchronize()
        ms.append((time.perf_counter() - t) * 1000)
        norm.append(chunk[0].to("cpu", torch.float32))
        env.append(post(chunk[0]).to("cpu", torch.float32))  # unnormalised, as rollout() passes it to the env
    out = {"arm": arm, "quant_arm": quant_arm, "noise_offset": noise_offset, "n_frames": len(frames),
           "norm": torch.stack(norm), "env": torch.stack(env), "ms": ms, "load_s": round(load_s, 1),
           "quant_s": round(quant_s, 1), "memory": mem | {
               "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2)},
           "quantization": report, **provenance()}
    (WORK / "chunks").mkdir(parents=True, exist_ok=True)
    torch.save(out, WORK / "chunks" / f"{arm}.pt")
    print(f"{time.strftime('%H:%M:%S')} arm {arm}: {len(frames)} frames, median {sorted(ms)[len(ms) // 2]:.0f} ms "
          f"per chunk, peak RSS {out['memory']['peak_rss_gb']} GB", flush=True)


def _stats(x) -> dict:
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    return {"mean": float(x.mean()), "median": float(np.median(x)), "p95": float(np.percentile(x, 95)),
            "max": float(x.max())}


def metrics(arm: dict, ref: dict, idx: list[int]) -> dict:
    import torch

    out = {}
    for space in ("norm", "env"):
        a, r = arm[space][idx].double(), ref[space][idx].double()  # (n, chunk, 7)
        d = a - r
        flat_a, flat_r = a.reshape(len(idx), -1), r.reshape(len(idx), -1)
        cos = torch.nn.functional.cosine_similarity(flat_a, flat_r, dim=1)
        out[space] = {
            "chunk_mse": _stats(d.pow(2).mean(dim=(1, 2))),
            "chunk_rel_mse": float(d.pow(2).sum() / r.pow(2).sum()),
            "chunk_cosine": _stats(cos),
            "chunk_max_abs": _stats(d.abs().amax(dim=(1, 2))),
            "first_action_mse": _stats(d[:, 0].pow(2).mean(dim=1)),
            "first_action_max_abs": _stats(d[:, 0].abs().amax(dim=1)),
            "per_dim_rmse_first_action": d[:, 0].pow(2).mean(dim=0).sqrt().tolist(),
        }
    # LIBERO's gripper command is the last dimension, about -1 (open) or +1 (close): a sign flip changes the grasp
    flips = (torch.sign(arm["env"][idx, 0, -1]) != torch.sign(ref["env"][idx, 0, -1])).sum()
    out["first_action_gripper_sign_flips"] = int(flips)
    out["exactly_equal_frames"] = int(sum(torch.equal(arm["norm"][i], ref["norm"][i]) for i in idx))
    return out


def cmd_report(a) -> None:
    import numpy as np
    import torch

    meta = json.loads((WORK / "frames_meta.json").read_text())
    data = torch.load(WORK / "frames.pt", weights_only=False)
    groups = [f["group"] for f in data["frames"]]
    ref = torch.load(WORK / "chunks" / "fp32.pt", weights_only=False)
    n = ref["n_frames"]
    groups = groups[:n]
    arms = {}
    for path in sorted((WORK / "chunks").glob("*.pt")):
        arm = torch.load(path, weights_only=False)
        if arm["n_frames"] != n:
            print(f"skipping {path.name}: {arm['n_frames']} frames, fp32 has {n}")
            continue
        ms = np.asarray(arm["ms"][3:])  # the first calls include MPS warm-up
        entry = {
            "arm": arm["arm"], "quant_arm": arm["quant_arm"], "noise_offset": arm["noise_offset"],
            "latency_ms_per_chunk": {"median": float(np.median(ms)), "p90": float(np.percentile(ms, 90)),
                                     "n": int(len(ms))},
            "load_s": arm["load_s"], "quantise_s": arm["quant_s"], "memory": arm["memory"],
            "quantization": arm["quantization"], "git_commit": arm["git"]["commit"],
            "git_dirty_code": arm["git"]["dirty_code"],
            "vs_fp32": {"all": metrics(arm, ref, list(range(n)))},
        }
        for g in dict.fromkeys(groups):
            entry["vs_fp32"][g] = metrics(arm, ref, [i for i in range(n) if groups[i] == g])
        arms[arm["arm"]] = entry
    out = {
        "what": "Action error of each quantisation arm against the fp32 policy on recorded LIBERO-Spatial task 0 "
                "observations, same flow-matching noise per frame for every arm (pilot)",
        "frames": {"n": n, "by_group": {g: groups.count(g) for g in dict.fromkeys(groups)},
                   "episodes": meta["episodes"], "every": meta["every"], "max_steps": meta["max_steps"],
                   "policy_path": meta["policy_path"], "noise_seed": NOISE_SEED,
                   "recorded_at_commit": meta["git"]["commit"]},
        "spaces": {"norm": "the policy's output (mean/std-normalised actions)",
                   "env": "after the policy postprocessor (the 7 numbers sent to LIBERO: dx dy dz droll dpitch dyaw "
                          "gripper)"},
        "machine": ref["machine"], "versions": ref["versions"],
        "arms": arms,
    }
    if a.smoke:
        out["smoke_episodes"] = smoke_summary(a.smoke)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "fidelity.json").write_text(json.dumps(out, indent=2))
    print(f"-> {RESULTS / 'fidelity.json'}")
    for name, e in arms.items():
        v = e["vs_fp32"]["all"]
        print(f"{name:12s} rel_mse {v['norm']['chunk_rel_mse']:.2e}  cos median {v['norm']['chunk_cosine']['median']:.5f}"
              f"  first-action max|d| (env) p95 {v['env']['first_action_max_abs']['p95']:.4f}  gripper flips "
              f"{v['first_action_gripper_sign_flips']}  equal {v['exactly_equal_frames']}/{n}  "
              f"{e['latency_ms_per_chunk']['median']:.0f} ms")


def smoke_summary(run_ids: list[str]) -> list[dict]:
    rows = []
    for rid in run_ids:
        run = P.DATA / "runs" / rid
        header = json.loads((run / "run.json").read_text())
        for line in (run / "episodes.jsonl").read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                rows.append({"run_id": rid, "quant": header.get("quant", "fp32"),
                             "commit": header["git"]["commit"], **{k: e[k] for k in (
                                 "episode_id", "seed", "success", "n_steps", "wall_s", "policy_ms_median",
                                 "step_ms_median")}})
    return rows


def cmd_all(a) -> None:
    py = sys.executable
    base = [py, __file__]
    common = ["--device", a.device] + (["--stop-by", a.stop_by] if a.stop_by else [])
    if not (WORK / "frames.pt").exists():
        subprocess.run(base + ["record", "--policy-path", a.policy_path] + common, check=True)
    for arm in a.arms:
        if (WORK / "chunks" / f"{arm}.pt").exists() and not a.redo:
            continue
        r = subprocess.run(base + ["arm", arm] + common + (["--max-frames", str(a.max_frames)] if a.max_frames else []))
        if r.returncode:
            print(f"arm {arm} stopped (exit {r.returncode}); report covers the arms done so far", flush=True)
            break
    subprocess.run(base + ["report"] + (["--smoke", *a.smoke] if a.smoke else []), check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("record", "arm", "all"):
        s = sub.add_parser(name)
        s.add_argument("--device", default="mps")
        s.add_argument("--stop-by", help="HH:MM today or YYYY-MM-DD HH:MM: start nothing that might run past it")
        if name in ("record", "all"):
            s.add_argument("--policy-path", default=str(P.SMOLVLA_LIBERO))
        if name == "record":
            s.add_argument("--every", type=int, default=3)
            s.add_argument("--per-episode", type=int, default=30)
            s.add_argument("--max-steps", type=int, default=120)
        if name == "arm":
            s.add_argument("arm")
        if name in ("arm", "all"):
            s.add_argument("--max-frames", type=int, default=None)
        if name == "all":
            s.add_argument("--arms", nargs="+", default=list(ARMS))
            s.add_argument("--redo", action="store_true", help="rerun arms that already have chunks")
            s.add_argument("--smoke", nargs="*", default=[], help="smoke-episode run ids to summarise")
    s = sub.add_parser("report")
    s.add_argument("--smoke", nargs="*", default=[], help="smoke-episode run ids to summarise")
    a = ap.parse_args()
    {"record": cmd_record, "arm": cmd_arm, "report": cmd_report, "all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
    main()
