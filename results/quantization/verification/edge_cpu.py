"""CPU-only edge cases: CK's fake_quant_weight / fake_quant_act vs my numpy reference (no policy)."""
import json, sys
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
import atlas.quantize as Q
sys.path.insert(0, "."); from qr2_lerobot_eval_probe import my_wq, my_qact_np
assert Q.__file__.startswith(sys.argv[1])
g = torch.Generator().manual_seed(1)
cases = {}
w = torch.randn(64, 96, generator=g)
w[3] = 0; w[5] = -0.0; w[7, :] = 0; w[7, 10] = 1e-40  # zero rows, -0 row, a subnormal-only row
w[9] = torch.arange(96) - 48.0                          # ties: amax 48 -> s = 48/127; exact multiples
w[11] = torch.full((96,), 3.0); w[11, 0] = -3.0         # all values at +-amax
w[13] = torch.randn(96, generator=g) * 1e30             # huge
w[15] = torch.randn(96, generator=g) * 1e-30            # tiny
bad = 0
for bits in (8, 4):
    for group in (None, 32):
        deq, codes, s = Q.fake_quant_weight(w, bits, group)
        mine = my_wq(w.numpy(), bits, group)[0]
        eq = np.array_equal(deq.numpy().view(np.uint32), mine.view(np.uint32))
        rows = deq.reshape(-1, group or 96)
        uniq = max(len(np.unique(r)) for r in rows.numpy())
        cases[f"w{bits}g{group}"] = {"bit_equal_mine": eq, "max_unique": uniq, "max_code": int(codes.abs().max()),
                                     "row7_codes_nonzero": int((codes[7] != 0).sum()), "nan": bool(torch.isnan(deq).any())}
x = torch.randn(4, 7, 300, generator=g) * 5
x[0, 0] = 0; x[1, 2] = -0.0; x[2, 3] = 1e-42; x[3, 1] = torch.randn(300, generator=g) * 1e35
for pt in (False, True):
    y = Q.fake_quant_act(x, 8, per_tensor=pt)
    mine = my_qact_np(x.numpy(), pt)
    rows = y.reshape(-1, 300).numpy()
    cases[f"act_per_tensor={pt}"] = {"bit_equal_mine": bool(np.array_equal(y.numpy().view(np.uint32), mine.view(np.uint32))),
                                     "value_equal_mine": bool(np.array_equal(y.numpy(), mine)),
                                     "max_unique_per_row": max(len(np.unique(r)) for r in rows),
                                     "nan": bool(torch.isnan(y).any()), "inf": bool(torch.isinf(y).any())}
print(json.dumps(cases, indent=1))
