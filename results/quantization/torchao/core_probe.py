"""Core-PyTorch int kernels on MPS/CPU (no torchao kernels), same toy model as ao_probe.

Usage: python core_probe.py <device> <dtype>
"""
import copy
import json
import sys
import time

import torch
import torch.nn as nn

from torchao.quantization.utils import (
    groupwise_affine_quantize_tensor,
    groupwise_affine_dequantize_tensor,
)

DEV = sys.argv[1]
DT = {"bf16": torch.bfloat16, "fp32": torch.float32}[sys.argv[2]]


def sync():
    if DEV == "mps":
        torch.mps.synchronize()


def make_model():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(960, 2560, bias=True), nn.SiLU(), nn.Linear(2560, 960, bias=False), nn.Linear(960, 960, bias=True))
    return m.to(device=DEV, dtype=DT).eval()


def make_input():
    g = torch.Generator().manual_seed(1)
    return torch.randn(2, 128, 960, generator=g).to(device=DEV, dtype=DT)


def timeit(model, x, reps=3, n=50):
    ts = []
    with torch.no_grad():
        for _ in range(10):
            model(x)
        sync()
        for _ in range(reps):
            t0 = time.perf_counter()
            for _ in range(n):
                model(x)
            sync()
            ts.append((time.perf_counter() - t0) / n * 1e3)
    return sorted(ts)[1]


def relmse(y, yref):
    y, yref = y.detach().float().cpu(), yref.detach().float().cpu()
    return float(((y - yref) ** 2).mean() / (yref ** 2).mean())


class Int8WO(nn.Module):  # aten._weight_int8pack_mm
    def __init__(self, lin):
        super().__init__()
        w = lin.weight.detach().float()
        s = w.abs().amax(1).clamp(min=1e-12) / 127
        self.register_buffer("wq", torch.round(w / s[:, None]).clamp(-128, 127).to(torch.int8))
        self.register_buffer("s", s.to(lin.weight.dtype))
        self.bias = lin.bias

    def forward(self, x):
        y = torch._weight_int8pack_mm(x.reshape(-1, x.shape[-1]), self.wq, self.s).reshape(*x.shape[:-1], -1)
        return y + self.bias if self.bias is not None else y


class Int4WO(nn.Module):  # aten._convert_weight_to_int4pack + _weight_int4pack_mm (tinygemm layout)
    def __init__(self, lin, g=32, fake=False):
        super().__init__()
        w = lin.weight.detach()
        wi, sz = groupwise_affine_quantize_tensor(w, 4, g, dtype=w.dtype)
        self.g, self.fake, self.bias = g, fake, lin.bias
        if fake:  # dequantise once = simulated fake-quant with identical qparams
            self.register_buffer("wdq", groupwise_affine_dequantize_tensor(wi, sz, 4, g).to(w.dtype))
        else:
            wu8 = wi  # already packed uint8 [N, K/2] in torchao 0.18
            self.register_buffer("packed", torch._convert_weight_to_int4pack(wu8, 2))
            self.register_buffer("sz", sz)

    def forward(self, x):
        if self.fake:
            return nn.functional.linear(x, self.wdq, self.bias)
        y = torch._weight_int4pack_mm(x.reshape(-1, x.shape[-1]), self.packed, self.g, self.sz).reshape(*x.shape[:-1], -1)
        return y + self.bias if self.bias is not None else y


class W8A8(nn.Module):  # aten._int_mm, per-token sym act, per-row sym weight
    def __init__(self, lin):
        super().__init__()
        w = lin.weight.detach().float()
        s = w.abs().amax(1).clamp(min=1e-12) / 127
        self.register_buffer("wqt", torch.round(w / s[:, None]).clamp(-128, 127).to(torch.int8).t().contiguous())
        self.register_buffer("s", s)
        self.bias = lin.bias

    def forward(self, x):
        x2 = x.reshape(-1, x.shape[-1]).float()
        xs = x2.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127
        xq = torch.round(x2 / xs).clamp(-128, 127).to(torch.int8)
        y = (torch._int_mm(xq, self.wqt).float() * xs * self.s).to(x.dtype).reshape(*x.shape[:-1], -1)
        return y + self.bias if self.bias is not None else y


def swap(model, fn):
    m = copy.deepcopy(model)
    for i, mod in enumerate(m):
        if isinstance(mod, nn.Linear):
            m[i] = fn(mod)
    return m


def main():
    base, x = make_model(), make_input()
    with torch.no_grad():
        yref = base(x)
    t_ref = timeit(base, x)
    print("RESULT " + json.dumps({"config": "UNQUANTISED", "device": DEV, "dtype": sys.argv[2], "ms": round(t_ref, 3)}), flush=True)
    variants = {
        "core_int8wo__weight_int8pack_mm": lambda l: Int8WO(l),
        "core_int4wo_g32__weight_int4pack_mm": lambda l: Int4WO(l, 32),
        "sim_int4wo_g32_same_qparams": lambda l: Int4WO(l, 32, fake=True),
        "core_w8a8__int_mm": lambda l: W8A8(l),
    }
    outs = {}
    for name, fn in variants.items():
        r = {"config": name, "device": DEV, "dtype": sys.argv[2]}
        try:
            m = swap(base, fn)
            with torch.no_grad():
                y = m(x)
            sync()
            outs[name] = y
            r.update(ok=True, out_device=str(y.device), rel_mse=relmse(y, yref))
            t = timeit(m, x)
            r.update(ms=round(t, 3), lat_ratio=round(t / t_ref, 2))
            bufs = {n: f"{b.dtype}{tuple(b.shape)}@{b.device.type}" for n, b in m[0].named_buffers()}
            r["layer0_buffers"] = bufs
        except Exception as e:
            r.update(ok=False, err=f"{type(e).__name__}: {str(e).strip().splitlines()[0][:300]}")
        print("RESULT " + json.dumps(r), flush=True)
    if "core_int4wo_g32__weight_int4pack_mm" in outs and "sim_int4wo_g32_same_qparams" in outs:
        print("RESULT " + json.dumps({"config": "kernel_vs_sim_int4_relmse",
                                      "rel_mse": relmse(outs["core_int4wo_g32__weight_int4pack_mm"], outs["sim_int4wo_g32_same_qparams"])}))


if __name__ == "__main__":
    main()
