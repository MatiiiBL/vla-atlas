"""qr-verify2: adversarial probe of atlas/quantize.py on the real SmolVLA. The file name contains `lerobot_eval`
so that other jobs' pgrep guards count this process as a policy process.

  PYTHONPATH=<CK> HF_HUB_OFFLINE=1 nice -n 15 python qr2_lerobot_eval_probe.py --checkout <CK> --policy P \
      --arms fp32 fp32lin w8a8 w4g32a8 [--old] [--ref] [--deep] [--hooked] --out out/X.json

Per arm and implementation, every policy is a fresh load (in this one process, one after another):
  ck   CK's atlas/quantize.py          (claims 1, 3)
  old  bfcf55a's atlas/quantize.py     (claim 4), loaded from bfcf55a/quantize_bfcf55a.py under another name
  ref  my own implementation of the documented rules, attached with forward hooks to a fresh policy whose
       modules are left as loaded (end-to-end check that rounding happens at the 527 layer inputs and nowhere else)
--toy builds a tiny CPU model with SmolVLA's module names instead (to test this script, no policy).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAT = "run_sweep.py|lerobot|atlas.finetune|atlas/finetune|quant_fidelity"
FRAMES = Path.home() / "vla-atlas-data/quantization/fidelity/frames.pt"
OLD_FILE = HERE / "bfcf55a" / "quantize_bfcf55a.py"
CUTOFF = time.mktime(time.strptime("2026-12-09 06:30", "%Y-%m-%d %H:%M"))
NOISE_SEED = 9_310_000
HEADS = {"model.state_proj", "model.action_in_proj", "model.action_out_proj", "model.action_time_mlp_in",
         "model.action_time_mlp_out"}
LM_HEAD = "model.vlm_with_expert.vlm.lm_head"


# --------------------------------------------------------------------------------------------- guard
def ancestors() -> set[int]:
    pids, pid = set(), os.getpid()
    while pid > 1 and pid not in pids:
        pids.add(pid)
        r = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True)
        try:
            pid = int(r.stdout.strip())
        except ValueError:
            break
    return pids


def guard(toy: bool) -> None:
    if time.time() >= CUTOFF:
        raise SystemExit("NOT LOADING: past 06:30 Wed Dec 9")
    if toy:
        return
    out = subprocess.run(["pgrep", "-f", PAT], capture_output=True, text=True).stdout
    mine, others = ancestors(), []
    for pid in (int(t) for t in out.split() if t.isdigit()):
        if pid in mine:
            continue
        cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout
        first = cmd.strip().splitlines()[0] if cmd.strip() else ""
        if first and "python" in first.split(" ")[0].lower():
            others.append(f"{pid} {first[:200]}")
    if others:
        raise SystemExit("NOT LOADING, other policy-like Python processes:\n  " + "\n  ".join(others))


# --------------------------------------------------------------------------------------------- layout (mine)
def my_component(name: str) -> str:
    if name == LM_HEAD:
        return "lm_head"
    if name in HEADS:
        return "heads"
    for key, comp in ((".vision_model.", "vision"), (".connector.", "connector"), (".text_model.", "llm"),
                      (".lm_expert.", "expert")):
        if key in name:
            return comp
    return "UNPLACED"


def weight_modules(policy):
    from torch import nn

    return [(n, m) for n, m in policy.named_modules() if isinstance(m, (nn.Linear, nn.Conv2d))]


# --------------------------------------------------------------------------------------------- my quantisers
def parse(arm: str) -> dict:
    """My own reading of the arm grammar for the arms used here."""
    table = {"fp32": dict(ref=True, w=None, g=None, a8=False, at=False),
             "fp32lin": dict(ref=False, w=None, g=None, a8=False, at=False),
             "w8": dict(ref=False, w=8, g=None, a8=False, at=False),
             "w8a8": dict(ref=False, w=8, g=None, a8=True, at=False),
             "w4g32a8": dict(ref=False, w=4, g=32, a8=True, at=False),
             "w4g32": dict(ref=False, w=4, g=32, a8=False, at=False)}
    return table[arm]


def my_wq(w32: np.ndarray, bits: int, group: int | None):
    """numpy float32: s = max|w| / qmax per (row, group), q = clip(rint(w / s)), deq = q * s."""
    qm = np.float32(2 ** (bits - 1) - 1)
    flat = w32.reshape(w32.shape[0], -1)
    g = flat.shape[1] if group is None else group
    G = flat.reshape(flat.shape[0], flat.shape[1] // g, g)
    amax = np.max(np.abs(G), axis=2, keepdims=True)
    s = np.where(amax > 0, amax / qm, np.float32(1)).astype(np.float32)
    q = np.clip(np.rint(G / s), -qm, qm).astype(np.float32)
    deq = (q * s).astype(np.float32).reshape(w32.shape)
    return deq, q.reshape(flat.shape[0], -1), amax.reshape(flat.shape[0], -1)


def my_qact(x32, per_tensor: bool):
    import torch

    amax = x32.abs().amax() if per_tensor else x32.abs().amax(dim=-1, keepdim=True)
    s = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    return torch.clamp(torch.round(x32 / s), -127, 127) * s


def my_qact_np(x32: np.ndarray, per_tensor: bool) -> np.ndarray:
    qm = np.float32(127)
    amax = np.max(np.abs(x32)) if per_tensor else np.max(np.abs(x32), axis=-1, keepdims=True)
    amax = np.asarray(amax, dtype=np.float32)
    s = np.where(amax > 0, amax / qm, np.float32(1)).astype(np.float32)
    return (np.clip(np.rint(x32 / s), -qm, qm) * s).astype(np.float32)


def max_unique_rows(t) -> int:
    import torch

    t = t.reshape(t.shape[0], -1)
    if t.shape[1] <= 1:
        return int(t.shape[1])
    s, _ = torch.sort(t, dim=1)
    return int((1 + (s[:, 1:] != s[:, :-1]).sum(1)).max())


def ibits(t):
    """A tensor's bits as an integer tensor (bitwise comparison: -0.0 != 0.0, NaN == NaN)."""
    import torch

    return t.view({torch.float32: torch.int32, torch.bfloat16: torch.int16, torch.float16: torch.int16}[t.dtype]) \
        if t.is_floating_point() else t


def beq(a, b) -> bool:
    import torch

    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    try:
        return bool(torch.equal(ibits(a), ibits(b)))
    except Exception:  # a dtype view the device does not support: compare on the CPU
        return bool(torch.equal(ibits(a.detach().cpu()), ibits(b.detach().cpu())))


def sha(t) -> str:
    import torch

    t = t.detach().to("cpu").contiguous()
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


# --------------------------------------------------------------------------------------------- loading
class Toy:  # built lazily (needs torch)
    pass


def build_toy():
    import torch
    from torch import nn

    torch.manual_seed(0)
    bf = torch.bfloat16

    class M(nn.Module):
        pass

    class ToyPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = M()
            m = self.model
            m.vlm_with_expert = M()
            v = m.vlm_with_expert
            v.vlm = M()
            v.vlm.model = M()
            v.vlm.model.vision_model = M()
            vm = v.vlm.model.vision_model
            vm.patch_embedding = nn.Conv2d(2, 64, 4, stride=4).to(bf)
            vm.pos = nn.Embedding(16, 64).to(bf)
            vm.fc1 = nn.Linear(64, 64).to(bf)
            v.vlm.model.connector = M()
            v.vlm.model.connector.proj = nn.Linear(64, 64, bias=False).to(bf)
            v.vlm.model.text_model = M()
            tm = v.vlm.model.text_model
            tm.embed_tokens = nn.Embedding(10, 64).to(bf)
            tm.q_proj = nn.Linear(64, 64, bias=False).to(bf)
            tm.norm = nn.LayerNorm(64).to(bf)
            v.vlm.lm_head = nn.Linear(64, 10, bias=False).to(bf)
            v.lm_expert = M()
            v.lm_expert.k_proj = nn.Linear(64, 64, bias=False)  # float32
            v.lm_expert.o_proj = nn.Linear(64, 64, bias=False).to(bf)
            m.state_proj = nn.Linear(32, 64)
            m.action_in_proj = nn.Linear(32, 64)
            m.action_out_proj = nn.Linear(64, 32)
            m.action_time_mlp_in = nn.Linear(128, 64)
            m.action_time_mlp_out = nn.Linear(64, 64)

        def reset(self):
            pass

        def predict_action_chunk(self, batch, noise=None):
            m, v = self.model, self.model.vlm_with_expert
            vm, tm = v.vlm.model.vision_model, v.vlm.model.text_model
            img = batch["img"].to(bf)
            h = vm.patch_embedding(img).flatten(2).transpose(1, 2)  # [1,16,64]
            h = vm.fc1(h + vm.pos.weight[None])
            h = v.vlm.model.connector.proj(h)
            h = torch.cat([h, tm.embed_tokens(batch["tok"])], 1)
            h = tm.norm(tm.q_proj(h)).to(torch.float32)
            st = m.state_proj(batch["state"])[:, None]
            kv = v.lm_expert.k_proj(torch.cat([h, st], 1))
            x = noise.clone()
            for i in range(3):
                a = m.action_in_proj(x)
                t = torch.full_like(a, 0.1 * i)
                at = m.action_time_mlp_out(torch.relu(m.action_time_mlp_in(torch.cat([a, t], -1))))
                ctx = torch.softmax(at @ kv.transpose(1, 2) / 8, -1) @ kv
                e = v.lm_expert.o_proj(ctx.to(bf)).to(torch.float32)
                x = x - 0.1 * m.action_out_proj(e)
            return x

    class Cfg:
        chunk_size = 50
        max_action_dim = 32

    return ToyPolicy().eval(), Cfg()


def toy_frames():
    import torch

    g = torch.Generator().manual_seed(5)
    return [{"batch": {"img": torch.rand(1, 2, 16, 16, generator=g) * 2 - 1,
                       "tok": torch.randint(0, 10, (1, 5), generator=g), "state": torch.randn(1, 32, generator=g)},
             "encoding": {}} for _ in range(4)]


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


class Ctx:
    def __init__(self, a):
        self.a = a
        self.toy = a.toy
        self.dev = "cpu" if a.toy else "mps"
        self.old = None

    def load(self, policy_path: str):
        guard(self.toy)
        t = time.perf_counter()
        if self.toy:
            policy, cfg = build_toy()
            return policy, cfg, 0.0
        import atlas
        import atlas.sweep
        from lerobot.envs.configs import LiberoEnvConfig

        ck = os.path.realpath(self.a.checkout)
        for mod in (atlas, atlas.sweep):
            assert os.path.realpath(mod.__file__).startswith(ck + "/atlas/"), (mod.__file__, ck)
        cfg = atlas.sweep.SweepConfig(run_id="qr-verify2-probe", policy_path=policy_path, device="mps")
        env_cfg = LiberoEnvConfig(task=cfg.suite, task_ids=[cfg.task_id], observation_height=cfg.observation_size,
                                  observation_width=cfg.observation_size)
        policy, policy_cfg, *_ = atlas.sweep.load_policy(cfg, env_cfg)
        return policy, policy_cfg, round(time.perf_counter() - t, 1)

    def impl(self, which: str):
        if which == "ck" and self.toy and os.environ.get("QR2_TOY_MUTANT"):  # negative control, toy only
            spec = importlib.util.spec_from_file_location("qr2_mutant", os.environ["QR2_TOY_MUTANT"])
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod
        if which == "ck":
            import atlas.quantize as Q

            if not self.toy:
                assert os.path.realpath(Q.__file__).startswith(os.path.realpath(self.a.checkout) + "/atlas/"), Q.__file__
            return Q
        if self.old is None:
            spec = importlib.util.spec_from_file_location("qr2_old_quantize_bfcf55a", OLD_FILE)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod  # dataclasses look their module up there
            spec.loader.exec_module(mod)
            self.old = mod
        return self.old

    def sync(self):
        import torch

        if self.dev == "mps":
            torch.mps.synchronize()

    def free(self):
        import torch

        gc.collect()
        if self.dev == "mps":
            torch.mps.empty_cache()

    def chunks(self, policy, policy_cfg, frames, idx):
        import torch

        out = []
        for i in idx:
            g = torch.Generator().manual_seed(NOISE_SEED + i)
            noise = torch.randn((1, policy_cfg.chunk_size, policy_cfg.max_action_dim), generator=g,
                                dtype=torch.float32)
            batch = unpack(frames[i], self.dev)
            policy.reset()
            with torch.inference_mode():
                c = policy.predict_action_chunk(batch, noise=noise)
            self.sync()
            out.append(c[0].to("cpu", torch.float32).clone())
        return torch.stack(out)


# --------------------------------------------------------------------------------------------- snapshots
def snapshot(policy):
    import torch
    import torch.nn.functional as F
    from torch import nn

    return {
        "sd": {k: v.detach().to("cpu", copy=True) for k, v in policy.state_dict().items()},
        "param_dtypes": {n: str(p.dtype) for n, p in policy.named_parameters()},
        "types": {n: type(m) for n, m in policy.named_modules()},
        "mod_dicts": {n: (sorted(m.__dict__), sorted(m._buffers), sorted(m._parameters), len(m._forward_hooks),
                          len(m._forward_pre_hooks)) for n, m in policy.named_modules()},
        "policy_dict": sorted(policy.__dict__),
        "globals": (F.linear, F.conv2d, nn.Linear.forward, nn.Conv2d.forward, nn.Conv2d._conv_forward, torch.matmul,
                    torch.nn.functional.softmax),
    }


def global_ids():
    import torch
    import torch.nn.functional as F
    from torch import nn

    return (F.linear, F.conv2d, nn.Linear.forward, nn.Conv2d.forward, nn.Conv2d._conv_forward, torch.matmul,
            torch.nn.functional.softmax)


def state_checks(policy, snap, exp_changed: set[str]) -> dict:
    after = policy.state_dict()
    keys_equal = list(snap["sd"]) == list(after)
    dtypes_equal = all(snap["sd"][k].dtype == after[k].dtype for k in snap["sd"]) and keys_equal
    changed = sorted(k for k in snap["sd"] if not beq(snap["sd"][k], after[k].detach().cpu()))
    kinds = Counter(k.rsplit(".", 1)[-1] for k in changed)
    by_comp = Counter(my_component(k.rsplit(".", 1)[0]) for k in changed)
    res = {
        "state_dict_keys_equal": keys_equal, "state_dict_dtypes_equal": dtypes_equal,
        "n_state_dict_values_changed": len(changed), "changed_kinds": dict(kinds), "changed_by_component": dict(by_comp),
        "changed_equals_expected": set(changed) == exp_changed,
        "changed_not_expected": sorted(set(changed) - exp_changed)[:20],
        "expected_not_changed": sorted(exp_changed - set(changed))[:20],
        "param_dtypes_unchanged": snap["param_dtypes"] == {n: str(p.dtype) for n, p in policy.named_parameters()},
        "module_types_unchanged": snap["types"] == {n: type(m) for n, m in policy.named_modules()},
        "global_functions_unchanged": all(a is b for a, b in zip(snap["globals"], global_ids())),
    }
    # untouched kinds, explicitly
    untouched = Counter()
    for k in snap["sd"]:
        mod_name, leaf = k.rsplit(".", 1)
        kind = ("lm_head" if mod_name == LM_HEAD else "target_weight" if k in exp_changed else
                "bias" if leaf == "bias" else "embedding" if "embed" in k else "norm" if "norm" in k else
                "other_weight" if leaf == "weight" else "other")
        untouched[kind + ("_changed" if k in changed else "_same")] += 1
    res["state_dict_entries_by_kind"] = dict(untouched)
    del after
    return res


# --------------------------------------------------------------------------------------------- claim-1 weight checks
def weight_checks(policy, sp: dict, tg: list[str], snap) -> tuple[dict, dict]:
    import torch

    mods = dict(policy.named_modules())
    bits, group = sp["w"], sp["g"]
    per = {"n_checked": 0, "qr_buffer_bad": [], "eff_value_mismatch": [], "eff_bit_mismatch": [],
           "weight_field_bit_mismatch": [], "max_unique_eff_per_channel": 0, "max_unique_eff_per_group": 0,
           "max_unique_weight_field_per_channel": 0, "max_abs_code": 0, "channels_maxcode_ne_qmax": 0,
           "all_zero_channels": 0, "eff_dtypes": Counter(), "orig_dtypes": Counter(), "qr_weight_none_for_fp32": 0}
    hashes = {}
    for n in tg:
        m = mods[n]
        w0 = snap["sd"][n + ".weight"]
        dt = w0.dtype
        per["orig_dtypes"][str(dt)] += 1
        if "_qr_weight" not in m._buffers or "_qr_weight" not in m._non_persistent_buffers_set:
            per["qr_buffer_bad"].append(n + " (no non-persistent _qr_weight)")
            continue
        qrw = m._buffers["_qr_weight"]
        if dt == torch.float32:
            if qrw is not None:
                per["qr_buffer_bad"].append(n + " (fp32 layer with a _qr_weight)")
            per["qr_weight_none_for_fp32"] += 1
            eff = m.weight.detach().cpu()
        else:
            if qrw is None or qrw.dtype != torch.float32 or qrw.shape != m.weight.shape or \
                    qrw.device != m.weight.device:
                per["qr_buffer_bad"].append(n)
                continue
            eff = qrw.detach().cpu()
        per["eff_dtypes"][str(eff.dtype)] += 1
        w32 = w0.float().numpy()
        if bits:
            deq, q, amax = my_wq(w32, bits, group)
            qm = 2 ** (bits - 1) - 1
            per["max_abs_code"] = max(per["max_abs_code"], int(np.abs(q).max()))
            rowmax = np.abs(q).max(axis=1)
            rowamax = amax.max(axis=1)
            per["channels_maxcode_ne_qmax"] += int(((rowmax != qm) & (rowamax > 0)).sum())
            per["all_zero_channels"] += int((rowamax == 0).sum())
        else:
            deq = w32
        effn = eff.numpy()
        if not np.array_equal(effn, deq):
            per["eff_value_mismatch"].append(n)
        if not np.array_equal(effn.view(np.uint32), deq.view(np.uint32)):
            per["eff_bit_mismatch"].append(n)
        wf = m.weight.detach().cpu()
        if not beq(wf, torch.from_numpy(deq).to(dt)):
            per["weight_field_bit_mismatch"].append(n)
        if bits:
            rows = eff.reshape(eff.shape[0], -1)
            per["max_unique_eff_per_channel"] = max(per["max_unique_eff_per_channel"], max_unique_rows(rows))
            if group:
                per["max_unique_eff_per_group"] = max(per["max_unique_eff_per_group"],
                                                      max_unique_rows(rows.reshape(-1, group)))
            per["max_unique_weight_field_per_channel"] = max(per["max_unique_weight_field_per_channel"],
                                                             max_unique_rows(wf.reshape(wf.shape[0], -1).float()))
        hashes[n] = (sha(eff), sha(wf))
        per["n_checked"] += 1
    per["eff_dtypes"], per["orig_dtypes"] = dict(per["eff_dtypes"]), dict(per["orig_dtypes"])
    for k in ("qr_buffer_bad", "eff_value_mismatch", "eff_bit_mismatch", "weight_field_bit_mismatch"):
        per["n_" + k] = len(per[k])
        per[k] = per[k][:20]
    if bits:
        bound = 2 ** bits - 1
        key = "max_unique_eff_per_group" if group else "max_unique_eff_per_channel"
        per["unique_bound"] = bound
        per["unique_within_bound"] = per[key] <= bound
    return per, hashes


def light_hashes(policy, tg: list[str]) -> dict:
    mods = dict(policy.named_modules())
    out = {}
    for n in tg:
        m = mods[n]
        qrw = m._buffers.get("_qr_weight")
        eff = m.weight if qrw is None else qrw
        out[n] = (sha(eff), sha(m.weight))
    return out


# --------------------------------------------------------------------------------------------- claim-1 hooked pass
def hooked_pass(ctx: Ctx, policy, policy_cfg, sp: dict, tg: list[str], Q, frames, fidx: int) -> tuple[dict, object]:
    import torch
    import torch.nn.functional as F
    from torch import nn

    wm = weight_modules(policy)
    tset = set(tg)
    cur = [None]
    calls, fq_calls = Counter(), Counter()
    fq_buf: dict[str, list] = {}
    fq_meta = Counter()
    st = {"out_mismatch": Counter(), "out_maxabs": 0.0, "qx_mismatch": Counter(), "fq_count_bad": Counter(),
          "max_unique_per_token": 0, "max_unique_per_token_by_comp": Counter(), "max_unique_patch_conv": 0,
          "calls_where_rounding_changed_input": 0, "calls_where_rounding_left_input": 0,
          "calls_out_differs_from_layer_dtype_path": 0, "calls_checked": 0, "codes_differ_vs_numpy_cpu": 0,
          "elements_vs_numpy_cpu": 0, "patch_conv_inputs": [], "x_dtypes_by_comp": {}, "a8_flags_seen": Counter()}
    first_seen: set[str] = set()
    a8 = sp["a8"]

    def pre(mod, args, _n):
        cur[0] = _n
        fq_buf[_n] = []

    def post(mod, args, out, _n, _conv):
        cur[0] = None
        calls[_n] += 1
        if _n not in tset:
            return
        x = args[0]
        comp = my_component(_n)
        st["x_dtypes_by_comp"].setdefault(comp, set()).add(f"{x.dtype}->{out.dtype}")
        x32 = x.to(torch.float32)
        per_tensor = _conv or sp["at"]
        qx = my_qact(x32, per_tensor) if a8 else x32
        qrw = mod._buffers.get("_qr_weight")
        W = mod.weight if qrw is None else qrw
        b = None if mod.bias is None else mod.bias.to(torch.float32)
        y = (F.conv2d(qx, W, b, mod.stride, mod.padding, mod.dilation, mod.groups) if _conv
             else F.linear(qx, W, b)).to(x.dtype)
        st["calls_checked"] += 1
        if not beq(y, out):
            st["out_mismatch"][comp] += 1
            st["out_maxabs"] = max(st["out_maxabs"], float((y.float() - out.float()).abs().max()))
        # what the layer computed in its own dtype, as nn.Linear/Conv2d would (only meaningful for fp32lin)
        if sp["w"] is None and not a8:
            yo = (F.conv2d(x, mod.weight, mod.bias, mod.stride, mod.padding, mod.dilation, mod.groups) if _conv
                  else F.linear(x, mod.weight, mod.bias))
            if not beq(yo.to(out.dtype), out):
                st["calls_out_differs_from_layer_dtype_path"] += 1
        fqs = fq_buf.get(_n, [])
        if a8:
            if len(fqs) != 1:
                st["fq_count_bad"][comp] += 1
                return
            theirs = fqs[0]
            if not beq(theirs, qx):
                st["qx_mismatch"][comp] += 1
            if per_tensor:
                u = int(torch.unique(theirs.detach().cpu()).numel())
                st["max_unique_patch_conv"] = max(st["max_unique_patch_conv"], u)
                st["patch_conv_inputs"].append({"shape": list(x.shape), "dtype": str(x.dtype),
                                                "min": float(x32.min()), "max": float(x32.max()), "unique": u})
            else:
                u = max_unique_rows(theirs.detach().cpu().reshape(-1, theirs.shape[-1]))
                st["max_unique_per_token"] = max(st["max_unique_per_token"], u)
                st["max_unique_per_token_by_comp"][comp] = max(st["max_unique_per_token_by_comp"][comp], u)
            if beq(theirs, x32):
                st["calls_where_rounding_left_input"] += 1
            else:
                st["calls_where_rounding_changed_input"] += 1
            if _n not in first_seen:  # MPS vs numpy-on-CPU activation codes, first call of every layer
                first_seen.add(_n)
                mine_np = my_qact_np(x32.cpu().numpy(), per_tensor)
                st["codes_differ_vs_numpy_cpu"] += int((mine_np != qx.cpu().numpy()).sum())
                st["elements_vs_numpy_cpu"] += int(mine_np.size)
        elif fqs:
            st["fq_count_bad"][comp] += 1

    orig_fq = Q.fake_quant_act
    outside = [0]

    def fq(x, bits, per_tensor=False, pow2=False):
        y = orig_fq(x, bits, per_tensor, pow2)
        n = cur[0]
        fq_meta[f"bits={bits},per_tensor={per_tensor},pow2={pow2}"] += 1
        if n is None:
            outside[0] += 1
        else:
            fq_calls[n] += 1
            fq_buf[n].append(y)
        return y

    handles = []
    for n, m in wm:
        conv = isinstance(m, nn.Conv2d)
        handles.append(m.register_forward_pre_hook(lambda mod, args, _n=n: pre(mod, args, _n)))
        handles.append(m.register_forward_hook(lambda mod, args, out, _n=n, _c=conv: post(mod, args, out, _n, _c)))
    Q.fake_quant_act = fq
    try:
        ch = ctx.chunks(policy, policy_cfg, frames, [fidx])
    finally:
        Q.fake_quant_act = orig_fq
        for h in handles:
            h.remove()
    res = {
        "frame": fidx,
        "targets_never_called": sorted(n for n in tg if calls[n] == 0)[:20],
        "n_targets_never_called": sum(1 for n in tg if calls[n] == 0),
        "non_targets_called": {n: calls[n] for n, _ in wm if n not in tset and calls[n]},
        "lm_head_calls": calls[LM_HEAD],
        "calls_by_component": {},
        "fake_quant_act_calls": sum(fq_calls.values()) + outside[0],
        "fake_quant_act_outside_target_forward": outside[0],
        "fake_quant_act_on_non_targets": sorted(n for n in fq_calls if n not in tset),
        "fake_quant_act_signatures": dict(fq_meta),
        "fq_calls_ne_expected": (sorted(n for n in tg if fq_calls[n] != calls[n]) if a8
                                 else sorted(n for n in tg if fq_calls[n]))[:20],
    }
    byc = {}
    for n in tg:
        byc.setdefault(my_component(n), []).append(calls[n])
    res["calls_by_component"] = {c: {"modules": len(v), "min": min(v), "max": max(v), "total": sum(v)}
                                 for c, v in byc.items()}
    st["out_mismatch"], st["qx_mismatch"], st["fq_count_bad"] = (dict(st["out_mismatch"]), dict(st["qx_mismatch"]),
                                                                  dict(st["fq_count_bad"]))
    st["max_unique_per_token_by_comp"] = dict(st["max_unique_per_token_by_comp"])
    st["x_dtypes_by_comp"] = {k: sorted(v) for k, v in st["x_dtypes_by_comp"].items()}
    st["patch_conv_inputs"] = st["patch_conv_inputs"][:4]
    st["a8_flags_seen"] = dict(st["a8_flags_seen"])
    res.update(st)
    return res, ch


# --------------------------------------------------------------------------------------------- the reference model
def attach_reference(policy, sp: dict, tg: list[str], dev: str) -> list:
    import torch
    import torch.nn.functional as F
    from torch import nn

    mods = dict(policy.named_modules())
    handles = []
    for n in tg:
        m = mods[n]
        w32 = m.weight.detach().cpu().float().numpy()
        deq = my_wq(w32, sp["w"], sp["g"])[0] if sp["w"] else w32
        W = torch.from_numpy(np.ascontiguousarray(deq)).to(dev)
        b = None if m.bias is None else m.bias.detach().to(torch.float32)
        conv = isinstance(m, nn.Conv2d)

        def hook(mod, args, out, _W=W, _b=b, _conv=conv):
            x = args[0]
            x32 = x.to(torch.float32)
            if sp["a8"]:
                x32 = my_qact(x32, _conv or sp["at"])
            y = (F.conv2d(x32, _W, _b, mod.stride, mod.padding, mod.dilation, mod.groups) if _conv
                 else F.linear(x32, _W, _b))
            return y.to(x.dtype)

        handles.append(m.register_forward_hook(hook))
    return handles


# --------------------------------------------------------------------------------------------- main
def run(a) -> None:
    import torch

    ctx = Ctx(a)
    if a.toy:
        frames = toy_frames()
        fidx = list(range(len(frames)))
    else:
        frames = torch.load(FRAMES, weights_only=False)["frames"]
        fidx = a.frames
    out = {"policy": a.policy, "checkout": a.checkout, "frames": fidx, "noise_seed": NOISE_SEED,
           "started": time.strftime("%Y-%m-%d %H:%M:%S"), "arms": {}, "env": {k: os.environ.get(k) for k in
                                                                              ("PYTHONPATH", "HF_HUB_OFFLINE")}}
    chunks, hashes = {}, {}
    out_path = Path(a.out)

    def save():
        out_path.write_text(json.dumps(out, indent=1, default=str))
        torch.save({"chunks": chunks, "hashes": hashes, "frames": fidx, "policy": a.policy}, out_path.with_suffix(".pt"))

    impls = []
    for arm in a.arms:
        impls.append(("ck", arm))
        if a.old and arm != "fp32":
            impls.append(("old", arm))
        if a.ref and arm != "fp32":
            impls.append(("ref", arm))
    for which, arm in impls:
        key = f"{which}:{arm}"
        t0 = time.perf_counter()
        sp = parse(arm)
        policy, policy_cfg, load_s = ctx.load(a.policy)
        r = {"load_s": load_s}
        if not a.toy:
            import atlas

            r["atlas_file"] = atlas.__file__
        wm = weight_modules(policy)
        comps = Counter(my_component(n) for n, _ in wm)
        r["linear_conv_by_component_mine"] = dict(comps)
        r["linear_conv_subclasses"] = [n for n, m in wm if type(m).__name__ not in ("Linear", "Conv2d")]
        r["instance_forwards_before"] = [n for n, m in policy.named_modules() if "forward" in m.__dict__]
        tg = [] if sp["ref"] else [n for n, _ in wm if my_component(n) in
                                   ("vision", "connector", "llm", "expert", "heads")]
        r["n_targets_mine"] = len(tg)
        deep = (a.deep or arm in a.deep_arms) and which == "ck"
        snap = snapshot(policy) if (deep or which == "old") else None
        handles = []
        if which in ("ck", "old"):
            Q = ctx.impl(which)
            r["impl_file"] = Q.__file__
            t = time.perf_counter()
            with torch.no_grad():
                rep = Q.quantize_policy(policy, arm)
            r["quantise_s"] = round(time.perf_counter() - t, 1)
            r["report"] = rep
            mods = dict(policy.named_modules())
            inst = sorted(n for n, m in mods.items() if "forward" in m.__dict__)
            r["instance_forward_set_equals_targets"] = inst == sorted(tg)
            r["instance_forwards_not_targets"] = sorted(set(inst) - set(tg))[:20]
            r["targets_without_instance_forward"] = sorted(set(tg) - set(inst))[:20]
            r["forward_funcs"] = dict(Counter(getattr(getattr(mods[n].__dict__["forward"], "__func__", None),
                                                      "__name__", "?") for n in inst))
            r["qr_attr_modules"] = sum(1 for m in mods.values() if "_qr_spec" in m.__dict__ or "_qr_weight" in m._buffers)
            if snap is not None:
                exp = {f"{n}.weight" for n in tg} if sp["w"] else set()
                r["state"] = state_checks(policy, snap, exp)
                if sp["ref"]:
                    r["fp32"] = {
                        "module_dicts_unchanged": snap["mod_dicts"] == {
                            n: (sorted(m.__dict__), sorted(m._buffers), sorted(m._parameters), len(m._forward_hooks),
                                len(m._forward_pre_hooks)) for n, m in policy.named_modules()},
                        "policy_dict_unchanged": snap["policy_dict"] == sorted(policy.__dict__)}
            if not sp["ref"]:
                if deep:
                    r["report_check"] = {
                        "modules_by_comp_match": {c: v["modules"] for c, v in rep["components"].items()}
                        == dict(Counter(my_component(n) for n in tg)),
                        "weights_by_comp_match": {c: v["weights"] for c, v in rep["components"].items()}
                        == dict(sum((Counter({my_component(n): mods[n].weight.numel()}) for n in tg), Counter())),
                        "total_modules": rep["quantised_modules"], "activation_sites": rep["activation_sites"]}
                    with torch.no_grad():
                        per, hs = weight_checks(policy, sp, tg, snap)
                    r["weights"] = per
                else:
                    hs = light_hashes(policy, tg)
                hashes[key] = hs
                r["eff_digest"] = hashlib.sha256("".join(hs[n][0] for n in tg).encode()).hexdigest()
                r["weight_field_digest"] = hashlib.sha256("".join(hs[n][1] for n in tg).encode()).hexdigest()
        else:  # ref
            handles = attach_reference(policy, sp, tg, ctx.dev)
        snap = None
        ctx.free()
        t = time.perf_counter()
        ch = ctx.chunks(policy, policy_cfg, frames, fidx)
        r["chunk_s"] = round(time.perf_counter() - t, 1)
        chunks[key] = ch
        r["chunk_digest"] = hashlib.sha256(ch.numpy().tobytes()).hexdigest()
        if deep and (a.hooked or a.toy) and not sp["ref"]:
            Q = ctx.impl("ck")
            hk, ch2 = hooked_pass(ctx, policy, policy_cfg, sp, tg, Q, frames, fidx[0])
            hk["hooked_chunk_equals_plain_chunk"] = bool(torch.equal(ibits(ch2[0]), ibits(ch[0])))
            r["hooked"] = hk
        for h in handles:
            h.remove()
        # comparisons available in this process
        cmp = {}
        for other in ("ck", "old", "ref"):
            ok = f"{other}:{arm}"
            if ok != key and ok in chunks:
                cmp[f"chunks_vs_{ok}"] = {"bit_identical": bool(torch.equal(ibits(chunks[ok]), ibits(ch))),
                                          "max_abs": float((chunks[ok] - ch).abs().max())}
            if ok != key and ok in hashes and key in hashes:
                cmp[f"hashes_vs_{ok}"] = {
                    "eff_equal_modules": sum(hashes[ok][n][0] == hashes[key][n][0] for n in tg),
                    "weight_field_equal_modules": sum(hashes[ok][n][1] == hashes[key][n][1] for n in tg),
                    "of": len(tg)}
        if arm != "fp32" and "ck:fp32" in chunks:
            cmp["max_abs_vs_ck:fp32"] = float((chunks["ck:fp32"] - ch).abs().max())
        r["compare"] = cmp
        r["total_s"] = round(time.perf_counter() - t0, 1)
        out["arms"][key] = r
        print(json.dumps({key: {k: v for k, v in r.items() if k not in ("report", "weights", "hooked", "state")}},
                         default=str)[:3000], flush=True)
        for k in ("state", "weights", "hooked"):
            if k in r:
                print(f"  {k}: " + json.dumps(r[k], default=str)[:2500], flush=True)
        del policy
        ctx.free()
        save()
    out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    print("->", out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkout", default="")
    ap.add_argument("--policy", default="toy")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--frames", type=int, nargs="+", default=[0, 60, 120, 150])
    ap.add_argument("--old", action="store_true")
    ap.add_argument("--ref", action="store_true")
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--deep-arms", nargs="*", default=[])
    ap.add_argument("--hooked", action="store_true")
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--out", required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
