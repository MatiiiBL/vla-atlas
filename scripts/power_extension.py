"""Power of the proposed category tests (PREREG_EXTENSION.md, E1), and the numerical check behind E3 (a): that the
simulated w8a8 product (two int8-valued operands, multiplied and summed in float32) equals the exact integer
accumulation times the scales, to float32 precision. Runs no policy.

  python scripts/power_extension.py [--sims 2000] [--out paper/quantization-robustness/power_extension.json]

E1 model (a conservative approximation): every episode is an independent categorical draw over success,
lift_no_place and no_lift, with the level's pooled fp32 rates from camera1-5x20x2 and camera2-7x20x2-fresh
(layouts 0-19, classified by scripts/failure_modes.py version 2; no layout heterogeneity, no shared chance within
a block, which overstates the variance of the contrast: for success it gives 1.42 against the 0.99 measured). The
quantised arm's probability of success at each shifted level is lowered by delta (absolute, in probability) and
that of one category raised by delta, so Delta_c = delta. Test: the exact sign-flip over layout totals of
scripts/analyze_quant.py; power counts rejections with Delta_c > 0 at the per-test level of a four-test Holm
family (alpha/4 for the first test, the worst case) and at alpha.

E3 check: random activations (with outlier channels) and weights at the model's layer sizes, quantised as in
atlas/quantize.py (w8a8: per-output-channel weights, per-token activations, symmetric, round-half-even); the
fake-quant output in float32 (numpy on the CPU, not atlas/quantize.py on MPS) against the exact integer
accumulation (int64) times the scales in float64. The last row is the worst case, every product at 127 x 127 with
the same sign: its accumulator (k x 127^2) is beyond 2^24, where float32 no longer holds every integer, so the
error exceeds one accumulator unit while the relative error stays at float32 precision.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_quant as Q  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
# pooled fp32 counts per level over 80 episodes (camera1 + camera2, layouts 0-19; failure_modes.py version 2)
COUNTS = {"stock": {"success": 49, "lift_no_place": 2, "no_lift": 29},
          "cam+20": {"success": 27, "lift_no_place": 18, "no_lift": 35},
          "cam+30": {"success": 27, "lift_no_place": 19, "no_lift": 34}}
CATS = ["success", "lift_no_place", "no_lift"]


def simulate(category: str, delta: float, layouts: int, blocks: int, sims: int, rng, alpha_first: float) -> dict:
    p_ref = {lv: np.array([COUNTS[lv][c] for c in CATS], float) / sum(COUNTS[lv].values()) for lv in COUNTS}
    p_q = {lv: p.copy() for lv, p in p_ref.items()}
    j = CATS.index(category)
    for lv in ("cam+20", "cam+30"):
        p_q[lv][0] -= delta
        p_q[lv][j] += delta
    rej_first = rej_alpha = 0
    for _ in range(sims):
        T = np.zeros(layouts, np.int64)
        for _ in range(blocks):
            for lv, w in (("stock", -2), ("cam+20", 1), ("cam+30", 1)):
                yq = rng.choice(len(CATS), size=layouts, p=p_q[lv]) == j
                yf = rng.choice(len(CATS), size=layouts, p=p_ref[lv]) == j
                T += w * (yq.astype(np.int64) - yf.astype(np.int64))
        p, _ = Q.signflip_p(T)
        pos = T.sum() > 0
        rej_first += (p < alpha_first) and pos
        rej_alpha += (p < 0.05) and pos
    return {"category": category, "delta_pts": 100 * delta, "layouts": layouts, "blocks": blocks,
            f"power_at_{alpha_first:g}": rej_first / sims, "power_at_0.05": rej_alpha / sims}


def int_gemm_check(rng) -> list[dict]:
    out = []
    for k, n in ((768, 768), (960, 2560), (2560, 960), (3072, 768), (12288, 960), (12288, 4)):
        if n == 4:  # worst case: every product 127 x 127, same sign
            sign = np.where(rng.random(k) < 0.5, -1.0, 1.0).astype(np.float32)
            x = np.tile(sign * 3.0, (8, 1)).astype(np.float32)
            w = np.tile(sign * 0.02, (n, 1)).astype(np.float32)
        else:
            x = rng.standard_normal((64, k)).astype(np.float32)
            x[:, rng.choice(k, 4, replace=False)] *= 30  # a few outlier channels, as in transformer activations
            w = (rng.standard_normal((n, k)) * 0.02).astype(np.float32)
        sx = np.abs(x).max(1, keepdims=True) / 127
        sw = np.abs(w).max(1, keepdims=True) / 127
        xq = np.clip(np.round(x / sx), -127, 127)
        wq = np.clip(np.round(w / sw), -127, 127)
        with np.errstate(all="ignore"):  # macOS Accelerate raises spurious FP flags in float32 matmul
            fake = (xq * sx).astype(np.float32) @ (wq * sw).astype(np.float32).T  # float32 matmul, as simulated
        assert np.isfinite(fake).all()
        acc = xq.astype(np.int64) @ wq.astype(np.int64).T  # what an integer kernel accumulates
        exact = acc.astype(np.float64) * sx.astype(np.float64) * sw.astype(np.float64).T
        step = (sx.astype(np.float64) * sw.astype(np.float64).T)  # one unit of the int32 accumulator
        out.append({"k": k, "n": n, "max_abs_accumulator": int(np.abs(acc).max()),
                    "int32_bound_k_x_127^2": int(k * 127 * 127),
                    "max_error_in_accumulator_units": float(np.max(np.abs(fake - exact) / step)),
                    "max_relative_error": float(np.max(np.abs(fake - exact)) / np.max(np.abs(exact)))})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO / "paper" / "quantization-robustness" / "power_extension.json")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    res = {"counts": COUNTS, "sims": a.sims, "seed": a.seed, "e1": [], "e3_int_gemm": int_gemm_check(rng)}
    for r in res["e3_int_gemm"]:
        print("E3", r, flush=True)
    for cat in ("lift_no_place", "no_lift"):
        for layouts, blocks in ((40, 1), (40, 2), (40, 3)):
            for delta in (0.0, 0.10, 0.17, 0.225):
                r = simulate(cat, delta, layouts, blocks, a.sims, rng, 0.0125)
                res["e1"].append(r)
                print("E1", r, flush=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
