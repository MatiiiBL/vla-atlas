"""Phase-1 toy checks of atlas/quantize.py (no checkpoint). Run with PYTHONPATH=<qr-quantize checkout>."""
import json, sys, numpy as np, torch, torch.nn.functional as F
from torch import nn
import atlas, atlas.quantize as Q
print("atlas from", atlas.__file__)
out = {}

# (a) gN on a Conv2d: which elements share a scale?
w = torch.randn(4, 3, 16, 16)
_, _, s = Q.fake_quant_weight(w, 4, group=32)
flat_idx = torch.arange(3 * 16 * 16).reshape(3, 16, 16)
g0 = (flat_idx < 32)  # elements in group 0
out["conv_g32"] = {"n_groups_per_channel": int(s.shape[1]),
                   "group0_spans_input_channels": sorted({int(c) for c in torch.nonzero(g0)[:, 0]}),
                   "group0_rows_kh": sorted({int(c) for c in torch.nonzero(g0)[:, 1]})}

# (b) "integer layer to float32 precision": F.linear(float32) vs exact int64 accumulate, CPU
torch.manual_seed(0)
res = {}
for K, bits in [(960, 8), (2560, 8), (12288, 8), (12288, 4), (3072, 4)]:
    W = torch.randn(256, K) * 0.02
    x = torch.randn(64, K) * 3
    x[:, :4] *= 40  # outlier features, as in LLM activations
    deq, codes, sw = Q.fake_quant_weight(W, bits)
    xq = Q.fake_quant_act(x, 8)
    sx = torch.where(x.abs().amax(-1, keepdim=True) > 0, x.abs().amax(-1, keepdim=True) / 127, 1)
    xi = torch.clamp(torch.round(x / sx), -127, 127).to(torch.int64)
    acc = xi @ codes.to(torch.int64).T  # exact
    exact = acc.double() * sx.double() * sw.double().T
    y32 = F.linear(xq, deq).double()
    lsb = (sx.double() * sw.double().T)
    err_lsb = ((y32 - exact).abs() / lsb)
    bf16_err = (F.linear(xq, deq).to(torch.bfloat16).double() - exact).abs() / lsb
    res[f"K{K}_w{bits}"] = {"max_err_in_acc_LSB": float(err_lsb.max()), "median_err_in_acc_LSB": float(err_lsb.median()),
                            "max_abs_acc_LSB": int(acc.abs().max()),
                            "bf16_output_rounding_max_err_LSB": float(bf16_err.max())}
out["fp32_vs_integer"] = res

# (c) rounding and division on MPS vs CPU (activations are quantised on the policy's device)
if torch.backends.mps.is_available():
    t = torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 126.5, -126.5])
    out["round_mps"] = torch.round(t.to("mps")).cpu().tolist()
    out["round_cpu"] = torch.round(t).tolist()
    torch.manual_seed(1)
    x = (torch.randn(4096, 960) * torch.logspace(-3, 2, 4096)[:, None]).to(torch.bfloat16).float()
    qc = Q.fake_quant_act(x, 8)
    qm = Q.fake_quant_act(x.to("mps"), 8).cpu()
    sx = x.abs().amax(-1, keepdim=True) / 127
    out["act_quant_mps_vs_cpu"] = {"elements": x.numel(), "n_differ": int((qc != qm).sum()),
                                   "n_codes_differ": int((torch.round(qc / sx) != torch.round(qm / sx)).sum())}
    # ties exactly at .5 on MPS through the fake_quant_act path: x = (k + 0.5) * s with s = 1 (amax 127)
    xt = torch.tensor([[127.0, 0.5, 1.5, 2.5, -0.5, -1.5, 3.5, 4.5]])
    out["act_ties_cpu"] = Q.fake_quant_act(xt, 8).tolist()
    out["act_ties_mps"] = Q.fake_quant_act(xt.to("mps"), 8).cpu().tolist()
    # weight path is on the CPU regardless of device (claim): check _quantize_module computes on CPU
# (d) hooks see the pre-quantisation input; state_dict keys unchanged; module dict additions
sys.path.insert(0, sys.argv[1] + "/tests")
import test_quantize as T
p = T.toy_policy()
keys0 = list(p.state_dict().keys())
dict0 = {n: set(m.__dict__) for n, m in p.named_modules()}
lin = p.model.vlm_with_expert.lm_expert.layers[0].mlp.up_proj
seen = {}
lin.register_forward_hook(lambda m, i, o: seen.update(inp=i[0].clone(), out=o.clone()))
rep = Q.quantize_policy(p, "w8a8")
x = torch.randn(2, 5, T.D).to(torch.bfloat16)
y = lin(x)
out["hook"] = {"hook_saw_raw_input": bool(torch.equal(seen["inp"], x)), "hook_saw_output": bool(torch.equal(seen["out"], y))}
out["state_dict_keys_unchanged"] = keys0 == list(p.state_dict().keys())
added = {}
for n, m in p.named_modules():
    d = set(m.__dict__) - dict0[n]
    if d:
        added.setdefault(tuple(sorted(d)), []).append(n)
out["attrs_added"] = {",".join(k): len(v) for k, v in added.items()}
out["buffers_added"] = sorted({b for n, m in p.named_modules() for b in m._buffers})
# (e) the fp32 head: .weight holds grid values exactly; bf16 layer .weight == bf16(_qr_weight)
h = p.model.action_out_proj
out["fp32_head_qr_weight_is_None"] = h._qr_weight is None
# (f) an accelerate-style hook (module.forward replaced) would be silently dropped by the per-instance forward
p2 = T.toy_policy()
called = []
m2 = p2.model.state_proj
orig = m2.forward
m2.forward = lambda x: (called.append(1), orig(x))[1]
Q.quantize_policy(p2, "w8")
m2(torch.randn(1, 8))
out["preexisting_instance_forward_kept"] = bool(called)
print(json.dumps(out, indent=1))
