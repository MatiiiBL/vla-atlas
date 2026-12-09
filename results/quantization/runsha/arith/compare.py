"""Does the run commit's atlas/quantize.py compute exactly what bfcf55a's did? CPU, no policy.

Loads both files as separate modules; compares fake_quant_weight / fake_quant_act on random tensors, then
quantises two copies of the test suite's toy SmolVLA with each version and compares every buffer and every
quantised layer's output, bit for bit. Usage: PYTHONPATH=<repo> python compare.py <repo>/tests
"""
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).parent
sys.path.insert(0, sys.argv[1])
import test_quantize as tq  # noqa: E402  (the toy policy)


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look the module up
    spec.loader.exec_module(mod)
    return mod


A, B = load("q_bfcf55a"), load("q_runsha")
res = {"weight_cases": 0, "weight_equal": 0, "act_cases": 0, "act_equal": 0, "arms": {}}
g = torch.Generator().manual_seed(123)
for (shape, dt, bits, group, pow2) in itertools.product(
        [(64, 128), (96, 3, 4, 4), (7, 32)], [torch.float32, torch.bfloat16], [8, 4], [None, 32], [False, True]):
    w = (torch.randn(shape, generator=g) * 0.05).to(dt)
    n_in = w[0].numel()
    if group and n_in % group:
        continue
    ra, rb = A.fake_quant_weight(w, bits, group, pow2), B.fake_quant_weight(w, bits, group, pow2)
    res["weight_cases"] += 1
    res["weight_equal"] += all(torch.equal(x, y) and x.dtype == y.dtype for x, y in zip(ra, rb))
for (shape, dt, per_tensor, pow2) in itertools.product(
        [(1, 50, 960), (2, 7, 320), (1, 3, 512, 512)], [torch.float32], [False, True], [False, True]):
    x = torch.randn(shape, generator=g) * 3
    x[..., 0] = 0  # a zero column
    ra, rb = A.fake_quant_act(x, 8, per_tensor, pow2), B.fake_quant_act(x, 8, per_tensor, pow2)
    res["act_cases"] += 1
    res["act_equal"] += torch.equal(ra, rb)

for arm in ["w8", "w4", "w8a8", "w4a8", "w4g8a8", "w8a8t", "w8a8p2", "fp32lin", "w4:expert", "fp32"]:
    pa, pb = tq.toy_policy(0), tq.toy_policy(0)
    repa, repb = A.quantize_policy(pa, arm), B.quantize_policy(pb, arm)
    sa, sb = pa.state_dict(), pb.state_dict()
    bufs_a = {n: b for n, b in pa.named_buffers()}
    bufs_b = {n: b for n, b in pb.named_buffers()}
    same_sd = sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
    same_bufs = bufs_a.keys() == bufs_b.keys() and all(torch.equal(bufs_a[k], bufs_b[k]) for k in bufs_a)
    n_layers = n_out_equal = 0
    gg = torch.Generator().manual_seed(7)
    mods_b = dict(pb.named_modules())
    for name, ma in pa.named_modules():
        if not isinstance(ma, (nn.Linear, nn.Conv2d)) or name.endswith("lm_head"):
            continue
        mb = mods_b[name]
        dt = ma.weight.dtype
        if isinstance(ma, nn.Conv2d):
            x = torch.randn((2, ma.in_channels, 8, 8), generator=gg).to(dt)
        else:
            x = torch.randn((2, 5, ma.in_features), generator=gg).to(dt)
        with torch.no_grad():
            ya, yb = ma(x), mb(x)
        n_layers += 1
        n_out_equal += torch.equal(ya, yb) and ya.dtype == yb.dtype
    rep_same = json.dumps(repa, sort_keys=True, default=str) == json.dumps(repb, sort_keys=True, default=str)
    res["arms"][arm] = {"state_dict_equal": same_sd, "buffers_equal": same_bufs, "n_buffers": len(bufs_a),
                        "layers": n_layers, "outputs_bit_equal": n_out_equal, "report_equal": rep_same}
print(json.dumps(res, indent=1))
ok = (res["weight_equal"] == res["weight_cases"] and res["act_equal"] == res["act_cases"]
      and all(v["state_dict_equal"] and v["buffers_equal"] and v["outputs_bit_equal"] == v["layers"]
              and v["report_equal"] for v in res["arms"].values()))
print("IDENTICAL" if ok else "DIFFERENT")
