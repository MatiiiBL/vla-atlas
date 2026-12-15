import json, torch, torch.nn.functional as F
import atlas.quantize as Q
torch.manual_seed(0); res = {}
for K, bits in [(960, 8), (2560, 8), (12288, 8), (12288, 4)]:
    W = torch.randn(256, K) * 0.02; x = torch.randn(64, K) * 3; x[:, :4] *= 40
    deq, codes, sw = Q.fake_quant_weight(W, bits)
    xq = Q.fake_quant_act(x, 8)
    sx = x.abs().amax(-1, keepdim=True) / 127
    acc = torch.clamp(torch.round(x / sx), -127, 127).to(torch.int64) @ codes.to(torch.int64).T
    exact = acc.double() * sx.double() * sw.double().T
    lsb = sx.double() * sw.double().T
    ym = F.linear(xq.to("mps"), deq.to("mps")).cpu().double()
    res[f"K{K}_w{bits}"] = {"mps_max_err_acc_LSB": float(((ym - exact).abs() / lsb).max()),
                            "mps_median_err_acc_LSB": float(((ym - exact).abs() / lsb).median())}
print(json.dumps(res, indent=1))
