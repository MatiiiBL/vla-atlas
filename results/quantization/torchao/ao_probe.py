"""Probe torchao quantize_ configs on toy Linear stacks, on cpu or mps.

Usage: python ao_probe.py <device> <dtype> [config_name ...]
Prints one JSON line per (config) to stdout, prefixed with RESULT.
"""
import copy
import json
import os
import sys
import time
import traceback
import warnings

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

import torchao
from torchao.quantization import quantize_
from torchao.quantization import (
    Int8WeightOnlyConfig,
    Int4WeightOnlyConfig,
    Int8DynamicActivationInt8WeightConfig,
    Int8DynamicActivationIntxWeightConfig,
    IntxWeightOnlyConfig,
)
from torchao.quantization.granularity import PerGroup, PerAxis

DEV = sys.argv[1]
DT = {"bf16": torch.bfloat16, "fp32": torch.float32}[sys.argv[2]]
ONLY = set(sys.argv[3:])
N_ITERS = 50


def sync():
    if DEV == "mps":
        torch.mps.synchronize()


def make_model():
    torch.manual_seed(0)
    m = nn.Sequential(
        nn.Linear(960, 2560, bias=True),
        nn.SiLU(),
        nn.Linear(2560, 960, bias=False),
        nn.Linear(960, 960, bias=True),
    )
    return m.to(device=DEV, dtype=DT).eval()


def make_input():
    g = torch.Generator().manual_seed(1)
    return torch.randn(2, 128, 960, generator=g).to(device=DEV, dtype=DT)


class OpLog(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        devs = set()
        cpu_nonscalar = False

        def visit(t):
            nonlocal cpu_nonscalar
            if isinstance(t, torch.Tensor):
                devs.add(t.device.type)
                if t.device.type == "cpu" and t.dim() > 0:
                    cpu_nonscalar = True
            elif isinstance(t, (list, tuple)):
                for x in t:
                    visit(x)

        for a in list(args) + list(kwargs.values()):
            visit(a)
        visit(out)
        key = str(func)
        rec = self.ops.setdefault(key, {"n": 0, "devs": set(), "cpu_nonscalar": False})
        rec["n"] += 1
        rec["devs"] |= devs
        rec["cpu_nonscalar"] |= cpu_nonscalar
        if any(k in key for k in ("mm", "linear", "matmul")):
            sig = tuple(str(a.dtype).replace("torch.", "") for a in args if isinstance(a, torch.Tensor))
            sig = sig + ("->", str(out.dtype).replace("torch.", "") if isinstance(out, torch.Tensor) else "?")
            rec.setdefault("sigs", set()).add(sig)
        return out


def inspect_weights(model):
    info = []
    q_bytes = 0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Sequential):
            continue
        w = getattr(mod, "weight", None)
        entry = {"mod": name, "mod_type": type(mod).__name__}
        if w is not None:
            entry["w_type"] = type(w).__name__ if not isinstance(w, nn.Parameter) or type(w) is not nn.Parameter else "Parameter"
            # unwrap Parameter subclass naming
            entry["w_cls"] = type(w).__name__
            names = getattr(w, "tensor_data_names", None)
            if names:
                parts = {}
                for n in names + list(getattr(w, "optional_tensor_data_names", []) or []):
                    t = getattr(w, n, None)
                    if isinstance(t, torch.Tensor):
                        parts[n] = f"{t.dtype}{tuple(t.shape)}@{t.device.type}"
                        q_bytes += t.numel() * t.element_size()
                entry["parts"] = parts
            elif type(w) in (torch.Tensor, nn.Parameter):
                entry["parts"] = {"plain": f"{w.dtype}{tuple(w.shape)}@{w.device.type}"}
                q_bytes += w.numel() * w.element_size()
        else:
            bufs = {n: f"{b.dtype}{tuple(b.shape)}@{b.device.type}" for n, b in mod.named_buffers(recurse=False)}
            params = {n: f"{p.dtype}{tuple(p.shape)}@{p.device.type}" for n, p in mod.named_parameters(recurse=False)}
            for b in list(mod.buffers(recurse=False)) + list(mod.parameters(recurse=False)):
                q_bytes += b.numel() * b.element_size()
            if bufs or params:
                entry["bufs"] = bufs
                entry["params"] = params
        if len(entry) > 2:
            info.append(entry)
    return info, q_bytes


def timeit(model, x, reps=3):
    ts = []
    with torch.no_grad():
        for _ in range(10):
            model(x)
        sync()
        for _ in range(reps):
            t0 = time.perf_counter()
            for _ in range(N_ITERS):
                model(x)
            sync()
            ts.append((time.perf_counter() - t0) / N_ITERS * 1e3)
    return sorted(ts)[len(ts) // 2]


def relmse(y, yref):
    y = y.detach().float().cpu()
    yref = yref.detach().float().cpu()
    return float(((y - yref) ** 2).mean() / (yref ** 2).mean())


# ---------------- simulated fake-quant baselines (pure torch) ----------------
def fq_weight(w, bits, group):
    # symmetric, per-row (group=None) or per-group
    wf = w.float()
    shp = wf.shape
    if group:
        wf = wf.reshape(shp[0], -1, group)
    qmax = 2 ** (bits - 1) - 1
    s = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / qmax
    q = torch.clamp(torch.round(wf / s), -qmax - 1, qmax)
    return (q * s).reshape(shp).to(w.dtype)


def fake_quant_model(model, bits, group):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, nn.Linear):
                mod.weight.copy_(fq_weight(mod.weight, bits, group))
    return m


def configs():
    cs = {
        "int8_wo": lambda: Int8WeightOnlyConfig(),
        "int4_wo_plain_g128": lambda: Int4WeightOnlyConfig(group_size=128),
        "int4_wo_tile4d_g128": lambda: Int4WeightOnlyConfig(group_size=128, int4_packing_format="tile_packed_to_4d"),
        "int4_wo_plainint32_g128": lambda: Int4WeightOnlyConfig(group_size=128, int4_packing_format="plain_int32"),
        "int4_wo_preshuffled_g128": lambda: Int4WeightOnlyConfig(group_size=128, int4_packing_format="preshuffled"),
        "intx4_wo_g32": lambda: IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(32)),
        "w8a8": lambda: Int8DynamicActivationInt8WeightConfig(),
        "w4a8_intx_g32": lambda: Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4, weight_granularity=PerGroup(32)),
        "w4a8_intx_opaque_g32": lambda: Int8DynamicActivationIntxWeightConfig(
            weight_dtype=torch.int4, weight_granularity=PerGroup(32), intx_packing_format="opaque_torchao_auto"),
        "mps_uintx4_g32": None,  # filled below (import may fail)
    }
    return cs


def run_one(name, cfg_fn, base, x, yref, t_ref):
    res = {"config": name, "device": DEV, "dtype": str(DT).replace("torch.", ""),
           "mps_fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0")}
    m = copy.deepcopy(base)
    with warnings.catch_warnings(record=True) as wq:
        warnings.simplefilter("always")
        try:
            if name == "mps_uintx4_g32":
                from torchao.experimental.quant_api import UIntxWeightOnlyConfig  # noqa
                import torchao.experimental.ops.mps  # noqa  (loads dylib)
                cfg = UIntxWeightOnlyConfig(bitwidth=4, group_size=32)
            else:
                cfg = cfg_fn()
            quantize_(m, cfg)
            res["quantize_ok"] = True
        except Exception as e:
            res["quantize_ok"] = False
            res["quantize_err"] = f"{type(e).__name__}: {str(e).strip().splitlines()[0][:300]}"
    res["quantize_warnings"] = sorted({str(w.message).splitlines()[0][:200] for w in wq})
    if not res["quantize_ok"]:
        return res
    winfo, qbytes = inspect_weights(m)
    res["weights"] = winfo
    res["stored_bytes"] = qbytes
    # 1) real (unlogged) forward: used for output/rel MSE
    with warnings.catch_warnings(record=True) as wf:
        warnings.simplefilter("always")
        try:
            with torch.no_grad():
                y = m(x)
            sync()
            res["forward_ok"] = True
        except Exception as e:
            res["forward_ok"] = False
            res["forward_err"] = f"{type(e).__name__}: {str(e).strip().splitlines()[0][:300]}"
            res["forward_tb_tail"] = traceback.format_exc().strip().splitlines()[-6:-1]
    res["forward_warnings"] = sorted({str(w.message).splitlines()[0][:200] for w in wf})
    if not res["forward_ok"]:
        return res
    # 2) separate logged forward: op/device/dtype trace (dispatch mode can perturb HOP paths)
    log = OpLog()
    try:
        with torch.no_grad(), log:
            ylog = m(x)
        sync()
        res["log_matches_real"] = bool(torch.equal(ylog.cpu(), y.cpu()))
    except Exception as e:
        res["log_err"] = f"{type(e).__name__}: {e}"
    res["ops"] = {k: {"n": v["n"], "devs": sorted(v["devs"]), "cpu_nonscalar": v["cpu_nonscalar"], "sigs": sorted(v.get("sigs", []))} for k, v in log.ops.items()}
    res["out_device"] = str(y.device)
    res["out_dtype"] = str(y.dtype)
    res["rel_mse"] = relmse(y, yref)
    try:
        t = timeit(m, x)
        res["ms_per_fwd"] = round(t, 3)
        res["lat_ratio"] = round(t / t_ref, 2)
    except Exception as e:
        res["timing_err"] = f"{type(e).__name__}: {e}"
    return res


def main():
    print(f"INFO torch={torch.__version__} torchao={torchao.__version__} dev={DEV} dtype={DT}", flush=True)
    base = make_model()
    x = make_input()
    with torch.no_grad():
        yref = base(x)
    sync()
    base_bytes = sum(mm.weight.numel() * mm.weight.element_size() for mm in base.modules() if isinstance(mm, nn.Linear))
    t_ref = timeit(base, x)
    print("RESULT " + json.dumps({"config": "UNQUANTISED", "device": DEV, "dtype": str(DT), "ms_per_fwd": round(t_ref, 3),
                                  "weight_bytes": base_bytes}), flush=True)
    # simulated fake-quant baselines
    for nm, bits, grp in [("SIM_fq_int8_perrow", 8, None), ("SIM_fq_int4_g32", 4, 32)]:
        fm = fake_quant_model(base, bits, grp)
        with torch.no_grad():
            y = fm(x)
        sync()
        t = timeit(fm, x)
        print("RESULT " + json.dumps({"config": nm, "device": DEV, "dtype": str(DT), "rel_mse": relmse(y, yref),
                                      "ms_per_fwd": round(t, 3), "lat_ratio": round(t / t_ref, 2)}), flush=True)
    for name, fn in configs().items():
        if ONLY and name not in ONLY:
            continue
        t0 = time.time()
        r = run_one(name, fn, base, x, yref, t_ref)
        r["wall_s"] = round(time.time() - t0, 1)
        print("RESULT " + json.dumps(r, default=str), flush=True)


if __name__ == "__main__":
    main()
