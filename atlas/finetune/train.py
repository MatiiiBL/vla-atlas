"""Fine-tune SmolVLA-LIBERO on rendered demos, on MPS, resumably.

  python -m atlas.finetune.train --config configs/finetune/render.yaml [--set key=value ...]
         [--stop-by "YYYY-MM-DD HH:MM"] [--max-steps N] [--out DIR]

Starts from the checkpoint the atlas evaluates (HuggingFaceVLA/smolvla_libero) with its own settings: only the
action expert and the state projection train (`train_expert_only`, frozen vision encoder), the loss is
SmolVLA's own flow-matching loss (`policy.forward`), and normalisation uses the checkpoint's own statistics
(its saved preprocessor), so the fine-tuned policy reads states and writes actions on the same scale.

Under OUT (default ~/vla-atlas-data/finetune/runs/<name>):
  config.json      the resolved config, the git commit, the machine
  train.jsonl      one line per log interval: step, loss, lr, seconds per step, MPS memory
  val.jsonl        held-out loss (demos 9 mod 10) at the stock view and at each rotated slot, fixed noise
  ckpt/last.pt     trainable weights, optimizer, scheduler, step, RNG: --resume picks it up (written atomically)
  policy/          the full policy in lerobot's format, loadable by scripts/run_sweep.py --policy-path;
                   rewritten at every checkpoint, so a run stopped by --stop-by still leaves one to evaluate
Exit code 3: stopped at --stop-by (or SIGTERM) after saving; run again with the same OUT to continue.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import signal
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

import atlas.paths as P

REPO = Path(__file__).resolve().parents[2]


@dataclass
class TrainConfig:
    name: str = "render"
    mode: str = "render"  # render | stock | image (atlas.finetune.data)
    renders: str = str(P.DATA / "finetune" / "renders" / "libero_spatial")
    tasks: list[int] | None = None  # None: every rendered task
    base_policy: str = str(P.SMOLVLA_LIBERO)
    device: str = "mps"
    batch_size: int = 8
    grad_accum: int = 1
    steps: int = 6000  # optimizer steps
    lr: float = 2e-5  # continued fine-tuning: a fifth of the original run's peak (1e-4)
    min_lr: float = 2e-6
    warmup: int = 200
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 1e-10
    grad_clip: float = 10.0
    p_stock: float = 0.25  # share of samples at the stock view (render) or left unwarped (image)
    train_vision: bool = False  # True also unfreezes the vision encoder (more memory, slower)
    num_workers: int = 2
    seed: int = 0
    log_every: int = 10
    val_every: int = 500
    val_samples: int = 64  # per view
    save_every: int = 250
    extra: dict = field(default_factory=dict)


def load_config(path: Path | None, overrides: list[str]) -> TrainConfig:
    raw = yaml.safe_load(path.read_text()) if path else {}
    for kv in overrides:
        k, v = kv.split("=", 1)
        raw[k] = yaml.safe_load(v)
    known = TrainConfig.__dataclass_fields__
    unknown = set(raw) - set(known)
    if unknown:
        raise SystemExit(f"unknown config keys: {sorted(unknown)}")
    if "betas" in raw:
        raw["betas"] = tuple(raw["betas"])
    for k, v in raw.items():
        if isinstance(getattr(TrainConfig, k, None), float) and isinstance(v, (int, str)):
            raw[k] = float(v)  # PyYAML reads 3e-5 (no decimal point) as a string
    return TrainConfig(**raw)


def lr_at(cfg: TrainConfig, step: int) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    x = min(1.0, (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup))
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * x))


def load_policy(cfg: TrainConfig):
    import torch  # noqa: F401
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.policies import make_policy, make_pre_post_processors

    pcfg = PreTrainedConfig.from_pretrained(cfg.base_policy)
    pcfg.pretrained_path = Path(cfg.base_policy)
    pcfg.device = cfg.device
    if cfg.train_vision:
        pcfg.freeze_vision_encoder = False
    policy = make_policy(cfg=pcfg, env_cfg=LiberoEnvConfig(task="libero_spatial"))
    pre, _ = make_pre_post_processors(
        policy_cfg=pcfg, pretrained_path=pcfg.pretrained_path,
        preprocessor_overrides={"device_processor": {"device": cfg.device},
                                "rename_observations_processor": {"rename_map": {}}},
    )
    return policy, pcfg, pre


def trainable(policy) -> dict:
    return {n: p for n, p in policy.named_parameters() if p.requires_grad}


class ResumableOrder:
    """Sample order: a fresh seeded permutation each epoch, cut into batches (an epoch's last partial batch
    is dropped). Resumes at any batch count, so an interrupted run sees the same samples in the same order as an
    uninterrupted one (not the same augmentation: which views it draws after the resume differs)."""

    def __init__(self, n: int, seed: int):
        self.n, self.seed = n, seed

    def batches(self, start_batch: int, batch: int):
        per_epoch = self.n // batch
        if per_epoch == 0:
            raise ValueError(f"batch {batch} is larger than the dataset ({self.n})")
        epoch, b = divmod(start_batch, per_epoch)
        while True:
            perm = np.random.default_rng([self.seed, epoch]).permutation(self.n)
            for k in range(b, per_epoch):
                yield perm[k * batch:(k + 1) * batch].tolist()
            epoch, b = epoch + 1, 0


def mps_memory() -> dict:
    import resource

    import torch

    rss = {"peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2)}  # bytes on macOS
    if not torch.backends.mps.is_available():
        return rss
    return rss | {"mps_alloc_gb": round(torch.mps.current_allocated_memory() / 2**30, 2),
            "mps_driver_gb": round(torch.mps.driver_allocated_memory() / 2**30, 2)}


def to_policy_batch(items: dict, pre) -> dict:
    batch = {k: v for k, v in items.items() if k not in ("angle", "warped")}
    return pre(batch)


def val_views(cfg: TrainConfig, renders: Path):
    """[(name, dataset)] for the held-out demos: the stock slot and each rotated slot."""
    from atlas.finetune.data import RenderedDemos

    stock = RenderedDemos(renders, "val", "stock", fixed_slot=0, tasks=cfg.tasks)
    n_slots = stock.demos[0]["index"].shape[0] - 1
    views = [("stock", stock)]
    views += [(f"slot{k}", RenderedDemos(renders, "val", "render", fixed_slot=k, tasks=cfg.tasks))
              for k in range(1, n_slots)]
    return views


def validate(policy, pre, views, cfg: TrainConfig) -> dict:
    import torch

    policy.eval()
    out = {}
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, ds in views:
            idx = np.linspace(0, len(ds) - 1, cfg.val_samples).astype(int)
            losses, angles = [], []
            for lo in range(0, len(idx), cfg.batch_size):
                chunk = [ds[int(i)] for i in idx[lo:lo + cfg.batch_size]]
                items = torch.utils.data.default_collate(chunk)
                angles += [abs(float(a)) for a in items["angle"]]
                b = to_policy_batch(items, pre)
                B = b["action"].shape[0]
                noise = torch.randn(B, policy.config.chunk_size, policy.config.max_action_dim, generator=g)
                t = torch.rand(B, generator=g) * 0.999 + 0.001
                loss, _ = policy.forward(b, noise=noise.to(cfg.device), time=t.to(cfg.device))
                losses.append(float(loss) * B)
            out[name] = {"loss": sum(losses) / len(idx), "mean_abs_angle": float(np.mean(angles))}
    policy.train()
    return out


def export_policy(policy, cfg: TrainConfig, out: Path) -> None:
    """The full policy in lerobot's format plus the base checkpoint's processor files (same normalisation)."""
    tmp = out / "policy.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    policy.save_pretrained(tmp)
    base = Path(cfg.base_policy)
    for f in base.iterdir():
        if f.name.startswith(("policy_preprocessor", "policy_postprocessor")):
            shutil.copy2(f, tmp / f.name)
    final = out / "policy"
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)


def save_ckpt(path: Path, policy, opt, step: int, samples: int) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"step": step, "samples": samples,
             "trainable": {n: p.detach().cpu() for n, p in trainable(policy).items()},
             "optimizer": opt.state_dict(), "torch_rng": torch.get_rng_state(),
             "mps_rng": torch.mps.get_rng_state() if torch.backends.mps.is_available() else None,
             "numpy_rng": np.random.get_state()}
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.rename(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--stop-by", help="'YYYY-MM-DD HH:MM': save and exit (code 3) before this time")
    ap.add_argument("--reserve-s", type=float, default=300.0, help="time kept for the last save and export")
    ap.add_argument("--max-steps", type=int, help="stop after this many steps in this session (smoke tests)")
    ap.add_argument("--no-export", action="store_true", help="skip writing policy/ (smoke tests)")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    out = a.out or P.DATA / "finetune" / "runs" / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    deadline = time.mktime(time.strptime(a.stop_by, "%Y-%m-%d %H:%M")) if a.stop_by else None

    import torch
    from torch.utils.data import DataLoader

    from atlas.finetune.data import RenderedDemos
    from atlas.sweep import git_state, machine_info

    cfg_path = out / "config.json"
    if cfg_path.exists():
        stored = json.loads(cfg_path.read_text())["config"]
        if stored != json.loads(json.dumps(asdict(cfg))):
            raise SystemExit(f"{cfg_path} has a different config; a resumed run must use the same one:\n"
                             f"  stored: {stored}\n  given:  {asdict(cfg)}")
    sessions = json.loads(cfg_path.read_text()).get("sessions", []) if cfg_path.exists() else []
    sessions.append({"git": git_state(REPO), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    cfg_path.write_text(json.dumps({"config": asdict(cfg), "machine": machine_info(), "sessions": sessions},
                                   indent=2) + "\n")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    renders = Path(cfg.renders)
    ds = RenderedDemos(renders, "train", cfg.mode, p_stock=cfg.p_stock, tasks=cfg.tasks)
    views = val_views(cfg, renders)
    print("train:", ds.summary(), "| val views:", [(n, len(v)) for n, v in views], flush=True)

    t_load = time.perf_counter()
    policy, pcfg, pre = load_policy(cfg)
    policy.train()
    params = trainable(policy)
    n_train = sum(p.numel() for p in params.values())
    n_all = sum(p.numel() for p in policy.parameters())
    print(f"policy loaded in {time.perf_counter() - t_load:.1f} s: {n_train / 1e6:.1f}M of {n_all / 1e6:.1f}M "
          f"parameters train", flush=True)
    opt = torch.optim.AdamW(list(params.values()), lr=cfg.lr, betas=cfg.betas, eps=1e-8,
                            weight_decay=cfg.weight_decay)

    step, samples, rng = 0, 0, None
    ckpt = out / "ckpt" / "last.pt"
    if ckpt.exists():
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        missing = set(params) - set(st["trainable"])
        if missing:
            raise SystemExit(f"checkpoint lacks {len(missing)} trainable tensors, e.g. {sorted(missing)[:3]}")
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(st["trainable"][n].to(p.device, p.dtype))
        opt.load_state_dict(st["optimizer"])
        rng = st  # restored once the DataLoader has drawn its base seed (below)
        step, samples = st["step"], st["samples"]
        print(f"resumed from {ckpt} at step {step}", flush=True)
    if step >= cfg.steps:
        print("already trained to", cfg.steps, "steps")
        label = out / "policy" / "atlas_finetune.json"
        if not a.no_export and (not label.exists() or json.loads(label.read_text())["step"] != step):
            export_policy(policy, cfg, out)
            label.write_text(json.dumps({"step": step, "steps_planned": cfg.steps, "complete": True,
                                         "config": asdict(cfg)}, indent=2) + "\n")
        return

    stop = {"signal": None}

    def on_term(signum, _frame):
        stop["signal"] = signum

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    order = ResumableOrder(len(ds), cfg.seed)
    loader = DataLoader(ds, batch_sampler=order.batches(samples // cfg.batch_size, cfg.batch_size), num_workers=cfg.num_workers,
                        persistent_workers=cfg.num_workers > 0, prefetch_factor=4 if cfg.num_workers else None)
    it = iter(loader)
    if rng is not None:
        torch.set_rng_state(rng["torch_rng"])
        np.random.set_state(rng["numpy_rng"])
        if rng.get("mps_rng") is not None and cfg.device == "mps":
            torch.mps.set_rng_state(rng["mps_rng"])
    log = (out / "train.jsonl").open("a")
    vlog = (out / "val.jsonl").open("a")
    if step == 0:
        v = validate(policy, pre, views, cfg)
        vlog.write(json.dumps({"step": 0, **v}) + "\n")
        vlog.flush()
        print("val @0", {k: round(x["loss"], 4) for k, x in v.items()}, flush=True)

    session_steps, t_last, data_s, last_saved, last_logged = 0, time.perf_counter(), 0.0, step, step
    exit_code = 0
    while step < cfg.steps:
        if stop["signal"] is not None:
            print(f"signal {stop['signal']}: saving and stopping", flush=True)
            exit_code = 3
            break
        if deadline and time.time() + a.reserve_s > deadline:
            print("stop-by reached: saving and stopping", flush=True)
            exit_code = 3
            break
        if a.max_steps is not None and session_steps >= a.max_steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(cfg, step)
        opt.zero_grad(set_to_none=True)
        loss_sum, angles, warped = 0.0, [], 0
        for _ in range(cfg.grad_accum):
            t0 = time.perf_counter()
            items = next(it)
            data_s += time.perf_counter() - t0
            angles += [abs(float(x)) for x in items["angle"]]
            warped += int(items["warped"].sum())
            batch = to_policy_batch(items, pre)
            loss, _ = policy.forward(batch)
            (loss / cfg.grad_accum).backward()
            loss_sum += loss.item() / cfg.grad_accum
            samples += cfg.batch_size
        gnorm = torch.nn.utils.clip_grad_norm_(list(params.values()), cfg.grad_clip)
        opt.step()
        step += 1
        session_steps += 1
        if step % cfg.log_every == 0 or session_steps <= 3:
            if cfg.device == "mps":
                torch.mps.synchronize()
            now = time.perf_counter()
            n = step - last_logged
            rec = {"step": step, "loss": round(loss_sum, 5), "grad_norm": round(float(gnorm), 4),
                   "lr": lr_at(cfg, step - 1), "s_per_step": round((now - t_last) / n, 3),
                   "data_s_per_step": round(data_s / n, 4), "mean_abs_angle": round(float(np.mean(angles)), 2),
                   "warped": warped, "time": time.strftime("%H:%M:%S"), **mps_memory()}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
            t_last, data_s, last_logged = now, 0.0, step
        if step % cfg.val_every == 0:
            v = validate(policy, pre, views, cfg)
            vlog.write(json.dumps({"step": step, **v}) + "\n")
            vlog.flush()
            print(f"val @{step}", {k: round(x["loss"], 4) for k, x in v.items()}, flush=True)
            t_last = time.perf_counter()
        if step % cfg.save_every == 0:
            save_ckpt(ckpt, policy, opt, step, samples)
            last_saved = step
            t_last = time.perf_counter()

    if step != last_saved:
        save_ckpt(ckpt, policy, opt, step, samples)
    if step >= cfg.steps:
        v = validate(policy, pre, views, cfg)
        vlog.write(json.dumps({"step": step, "final": True, **v}) + "\n")
    if not a.no_export:
        export_policy(policy, cfg, out)
        (out / "policy" / "atlas_finetune.json").write_text(json.dumps(
            {"step": step, "steps_planned": cfg.steps, "complete": step >= cfg.steps, "config": asdict(cfg)},
            indent=2) + "\n")
    print(f"saved at step {step}/{cfg.steps} -> {out}", flush=True)
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
