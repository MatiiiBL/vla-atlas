"""Pre-registered analysis of the quantisation x distribution-shift experiment
(paper/quantization-robustness/PREREG.md). Reads run_sweep.py's episodes.jsonl; runs no policy.

  python scripts/analyze_quant.py --arm fp32=RUN[,RUN...] --arm int8=RUN[,...] --arm int4=RUN[,...] \
      --test H1a=fp32:int8:camera:20,30 --test H1b=fp32:int4:camera:20,30 [--runs-dir DIR] [--out FILE.json]
  python scripts/analyze_quant.py --repro RUN_A RUN_B     # same cells, same actions? (the reuse check)

A cell is (factor level, initial state, seed). Every factor's stock level (camera 0, lighting 1.0) renders the
same unmodified scene, so stock episodes from any factor are one cell ("stock"); PREREG.md records the check that
made this safe (identical actions across factors). A block is (initial state = layout, seed). One arm's episodes
of one block at the stock level and at every shift level form a complete block for that arm.

Primary statistic (PREREG.md, "Primary test"), for a quantised arm q against the control arm f:
  for every block b complete in both arms, with S the shift levels and k = |S|,
      d_b = sum_{l in S} (Y_q(b,l) - Y_f(b,l)) - k (Y_q(b,stock) - Y_f(b,stock))      (an integer)
  T_i  = sum of d_b over the blocks of layout i
  estimate  Delta = sum_b d_b / (k * n_blocks): how much more (negative) or less (positive) success the quantised
            arm loses under the shift than the control, in success-rate units
  p         two-sided sign-flip permutation over layouts: P(|sum_i e_i T_i| >= |sum_i T_i|), e_i = +-1, exact
            (the distribution of the signed sum by convolution, any number of layouts)
  interval  95% cluster bootstrap over layouts (10,000 draws, seeded), percentile; approximate (it undercovers
            slightly at these sizes).
  Holm      over every --test of one call (one call per pre-registered family).
Sensitivity (logit scale): conditional logistic regression stratified by block, covariates quant, shift,
quant x shift; Wald test of the interaction with a layout-clustered sandwich variance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from atlas.factors import FACTORS  # noqa: E402

STOCK = "stock"
BOOT = 10_000
Z = 1.959963984540054


# --- loading -----------------------------------------------------------------------------------------------
def cell_level(e: dict) -> object:
    """The level key of an episode: "stock" for any factor's stock level, else (factor, level)."""
    f = FACTORS[e["factor"]]
    return STOCK if float(e["level"]) == f.stock else (e["factor"], float(e["level"]))


def read_episodes(run_dir: Path) -> list[dict]:
    p = run_dir / "episodes.jsonl"
    if not p.exists():
        raise SystemExit(f"no episodes.jsonl in {run_dir}")
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def cells(episodes: list[dict], label: str = "") -> dict[tuple, dict]:
    """{(level key, init_state, seed): episode}. A cell recorded twice must agree on success and n_steps
    (episodes are deterministic given the cell, the weights and the code); disagreement is an error."""
    out: dict[tuple, dict] = {}
    for e in episodes:
        k = (cell_level(e), int(e["init_state"]), int(e["seed"]))
        if k in out:
            a = out[k]
            if (bool(a["success"]), a["n_steps"]) != (bool(e["success"]), e["n_steps"]):
                raise ValueError(f"{label}: cell {k} recorded twice with different outcomes "
                                 f"({a['episode_id']}: {a['success']}/{a['n_steps']} vs "
                                 f"{e['episode_id']}: {e['success']}/{e['n_steps']}): determinism broken")
            continue
        out[k] = e
    return out


def load_arm(spec: list[str], runs_dir: Path, label: str) -> dict[tuple, bool]:
    eps: list[dict] = []
    for rid in spec:
        eps += read_episodes(runs_dir / rid)
    return {k: bool(e["success"]) for k, e in cells(eps, label).items()}


# --- the primary statistic ---------------------------------------------------------------------------------
def shift_keys(factor: str, shift: list[float]) -> list[tuple]:
    f = FACTORS[factor]
    for s in shift:
        if float(s) == f.stock:
            raise ValueError(f"shift level {s} is {factor}'s stock level")
    return [(factor, float(s)) for s in shift]


def complete_blocks(ctrl: dict, arm: dict, skeys: list[tuple]) -> list[tuple[int, int]]:
    """(layout, seed) blocks that both arms recorded at the stock level and at every shift level."""
    need = [STOCK, *skeys]
    stock = {(i, s) for (lv, i, s) in ctrl if lv == STOCK} & {(i, s) for (lv, i, s) in arm if lv == STOCK}
    return sorted(b for b in stock if all((lv, *b) in ctrl and (lv, *b) in arm for lv in need))


def block_contrasts(ctrl: dict, arm: dict, skeys: list[tuple]) -> dict[int, list[int]]:
    """{layout: [d_b for each complete block]} (d_b as in the module docstring)."""
    k = len(skeys)
    out: dict[int, list[int]] = defaultdict(list)
    for i, s in complete_blocks(ctrl, arm, skeys):
        d = sum(int(arm[(lv, i, s)]) - int(ctrl[(lv, i, s)]) for lv in skeys)
        d -= k * (int(arm[(STOCK, i, s)]) - int(ctrl[(STOCK, i, s)]))
        out[i].append(d)
    return dict(out)


def signflip_p(t) -> tuple[float, str]:
    """Exact two-sided sign-flip p for integer cluster totals t: P(|sum e_i t_i| >= |sum t_i|) over all 2^n sign
    vectors, computed by convolving the two-point distributions of e_i t_i (exact for any number of layouts)."""
    obs = abs(sum(int(v) for v in t))
    t = [abs(int(v)) for v in t if int(v) != 0]
    if not t:
        return 1.0, "exact"
    total = sum(t)
    dist = np.zeros(2 * total + 1)  # index = value + total; probabilities, exact in binary for n <= 52
    dist[total] = 1.0
    for v in t:
        dist = 0.5 * (np.roll(dist, v) + np.roll(dist, -v))  # no wrap: |partial sums| <= total
    vals = np.arange(-total, total + 1)
    return float(min(1.0, dist[np.abs(vals) >= obs].sum())), "exact"


def interaction(ctrl: dict, arm: dict, factor: str, shift: list[float], seed: int = 0, boot: int = BOOT) -> dict:
    rng = np.random.default_rng(seed)
    skeys = shift_keys(factor, shift)
    k = len(skeys)
    by_layout = block_contrasts(ctrl, arm, skeys)
    layouts = sorted(by_layout)
    n_blocks = sum(len(v) for v in by_layout.values())
    if n_blocks == 0:
        return {"blocks": 0, "layouts": 0}
    t = np.array([sum(by_layout[i]) for i in layouts], np.int64)
    nb = np.array([len(by_layout[i]) for i in layouts], np.int64)
    p, method = signflip_p(t)
    draws = rng.integers(0, len(layouts), size=(boot, len(layouts)))
    bs = t[draws].sum(1) / (k * nb[draws].sum(1))

    used = complete_blocks(ctrl, arm, skeys)

    def rates(cs: dict) -> dict:
        r = {}
        for lv in [STOCK, *skeys]:
            n_ok = sum(cs[(lv, *b)] for b in used)
            r["stock" if lv == STOCK else f"{lv[0]} {lv[1]:g}"] = {
                "successes": int(n_ok), "n": len(used), "rate": n_ok / len(used), "wilson95": wilson(n_ok, len(used))}
        r["drop"] = float(np.mean([np.mean([cs[(lv, *b)] for lv in skeys]) - cs[(STOCK, *b)] for b in used]))
        return r

    # descriptive: the quantised arm's main effect at the stock view, same clustering
    ts = np.array([sum(int(arm[(STOCK, i, s)]) - int(ctrl[(STOCK, i, s)]) for (i2, s) in used if i2 == i)
                   for i in layouts], np.int64)
    p_stock, _ = signflip_p(ts)
    return {
        "factor": factor, "shift": [float(s) for s in shift], "blocks": int(n_blocks), "layouts": len(layouts),
        "stock_difference": {"diff": float(ts.sum() / n_blocks), "p_signflip_layouts": float(p_stock),
                             "note": "descriptive: quantised minus control at the stock view"},
        "control": rates(ctrl), "quantised": rates(arm),
        "delta": float(t.sum() / (k * n_blocks)),
        "delta_ci95_cluster_bootstrap": np.percentile(bs, [2.5, 97.5]).tolist(),
        "layouts_more_drop": int((t < 0).sum()), "layouts_less_drop": int((t > 0).sum()),
        "layouts_tied": int((t == 0).sum()),
        "p_signflip_layouts": float(p), "p_method": method,
        "T_by_layout": {int(i): int(v) for i, v in zip(layouts, t)},
    }


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p, d = k / n, 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


# --- multiplicity ------------------------------------------------------------------------------------------
def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps, kind="stable")
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


# --- logit-scale sensitivity: conditional logistic regression ----------------------------------------------
def _stratum(x: np.ndarray, y: np.ndarray, beta: np.ndarray):
    """log conditional likelihood of one stratum, its score and its observed information (exact, by the
    elementary-symmetric-function recursion over subsets of size sum(y))."""
    n, p = x.shape
    k = int(y.sum())
    if k == 0 or k == n:
        return 0.0, np.zeros(p), np.zeros((p, p))
    w = np.exp(x @ beta)
    B = np.zeros(k + 1)
    G = np.zeros((k + 1, p))
    H = np.zeros((k + 1, p, p))
    B[0] = 1.0
    for j in range(n):
        xj, wj = x[j], w[j]
        for m in range(min(j + 1, k), 0, -1):
            H[m] += (H[m - 1] + np.outer(G[m - 1], xj) + np.outer(xj, G[m - 1]) + B[m - 1] * np.outer(xj, xj)) * wj
            G[m] += (G[m - 1] + B[m - 1] * xj) * wj
            B[m] += B[m - 1] * wj
    mean = G[k] / B[k]
    info = H[k] / B[k] - np.outer(mean, mean)
    sx = x[y == 1].sum(0)
    return float(sx @ beta - math.log(B[k])), sx - mean, info


def clogit(strata: list[tuple[np.ndarray, np.ndarray]], clusters: list[int], iters: int = 50) -> dict:
    """Newton-Raphson conditional logit. Returns beta, model and layout-clustered (sandwich) standard errors;
    "estimable": False when the information is singular or the fit does not converge (separation)."""
    p = strata[0][0].shape[1]
    beta = np.zeros(p)
    for _ in range(iters):
        score, info = np.zeros(p), np.zeros((p, p))
        for x, y in strata:
            _, s, h = _stratum(x, y, beta)
            score += s
            info += h
        try:
            step = np.linalg.solve(info, score)
        except np.linalg.LinAlgError:
            return {"estimable": False}
        beta = beta + step
        if np.max(np.abs(step)) < 1e-9:
            break
        if np.max(np.abs(beta)) > 25:  # no finite maximum: record which way the fit was running
            return {"estimable": False, "reason": "separation", "beta_at_stop": beta.tolist()}
    else:
        return {"estimable": False}
    info = np.zeros((p, p))
    scores: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(p))
    for (x, y), c in zip(strata, clusters):
        _, s, h = _stratum(x, y, beta)
        info += h
        scores[c] = scores[c] + s
    if np.min(np.linalg.eigvalsh(info)) <= 1e-8 * max(1.0, float(np.max(np.abs(info)))):
        return {"estimable": False}
    inv = np.linalg.inv(info)
    meat = sum(np.outer(u, u) for u in scores.values())
    robust = inv @ meat @ inv
    return {"estimable": True, "beta": beta.tolist(), "se_model": np.sqrt(np.maximum(np.diag(inv), 0)).tolist(),
            "se_cluster": np.sqrt(np.maximum(np.diag(robust), 0)).tolist()}


def logit_interaction(ctrl: dict, arm: dict, factor: str, shift: list[float]) -> dict:
    """Strata = complete blocks; rows = (arm, level); covariates [quant, shift, quant x shift]."""
    from scipy.stats import norm

    skeys = shift_keys(factor, shift)
    strata, clusters = [], []
    for i, s in complete_blocks(ctrl, arm, skeys):
        rows, ys = [], []
        for q, cs in ((0, ctrl), (1, arm)):
            for lv in [STOCK, *skeys]:
                sh = 0 if lv == STOCK else 1
                rows.append([q, sh, q * sh])
                ys.append(int(cs[(lv, i, s)]))
        strata.append((np.array(rows, float), np.array(ys)))
        clusters.append(i)
    if not strata:
        return {"estimable": False}
    fit = clogit(strata, clusters)
    if not fit["estimable"]:
        b = fit.get("beta_at_stop")
        if b is not None and abs(b[2]) > 10:  # the interaction itself diverges: its sign is its direction
            fit["interaction_diverges"] = 1 if b[2] > 0 else -1
        return fit
    b, se = fit["beta"][2], fit["se_cluster"][2]
    fit.update({"log_ratio_of_odds_ratios": b, "ci95": [b - Z * se, b + Z * se],
                "p_wald_cluster": float(2 * norm.sf(abs(b) / se)) if se > 0 else None,
                "covariates": ["quant", "shift", "quant x shift"]})
    return fit


# --- the reuse check ---------------------------------------------------------------------------------------
def repro(run_a: Path, run_b: Path) -> dict:
    """Cells both runs recorded: same success and n_steps, identical stored actions (meta.json, 4 decimals), and
    byte-identical poses.npy (every body's pose after every step, float32). The reuse check passes ("pass": true)
    only if every shared cell is identical in poses.npy; with no shared cell (either run absent or not overlapping)
    it neither passes nor fails ("pass": null): the cells are missing, not different."""
    if not (run_a / "episodes.jsonl").exists() or not (run_b / "episodes.jsonl").exists():
        return {"shared": 0, "pass": None,
                "note": f"no episodes.jsonl in {[r.name for r in (run_a, run_b) if not (r / 'episodes.jsonl').exists()]}"}
    a = cells(read_episodes(run_a), str(run_a))
    b = cells(read_episodes(run_b), str(run_b))
    shared = sorted(set(a) & set(b), key=str)
    out = {"shared": len(shared), "same_outcome": 0, "identical_actions": 0, "identical_poses": 0, "differ": []}
    for k in shared:
        ea, eb = a[k], b[k]
        da, db = (r / "episodes" / e["episode_id"] for r, e in ((run_a, ea), (run_b, eb)))
        same = bool(ea["success"]) == bool(eb["success"]) and ea["n_steps"] == eb["n_steps"]
        acts = [json.loads((d / "meta.json").read_text())["actions"] for d in (da, db)]
        poses = [hashlib.sha256((d / "poses.npy").read_bytes()).hexdigest() if (d / "poses.npy").exists() else None
                 for d in (da, db)]
        out["same_outcome"] += same
        out["identical_actions"] += acts[0] == acts[1]
        ident = poses[0] is not None and poses[0] == poses[1]
        out["identical_poses"] += ident
        if not ident:
            out["differ"].append(str(k))
    out["pass"] = None if not shared else out["identical_poses"] == out["shared"]
    return out


# --- run.json checks (PREREG.md section 11) -----------------------------------------------------------------
SAME_CONFIG = ("suite", "task_id", "repeat_seed_stride", "device", "n_action_steps", "observation_size", "max_steps")


def check_runs(arm_runs: dict[str, list[Path]], expect_quant: dict[str, str] | None = None,
               expect_policy: dict[str, str] | None = None, expect_commit: dict[str, str] | None = None,
               allow_os_change: bool = False) -> dict:
    """Every run: a run.json; every session with no uncommitted outcome code. Within an arm: one quantisation arm
    (run.json "quant", absent = fp32: W2's runs record it only when quantised) and one policy path. Across all
    runs: the same task settings, package versions and machine record (model, chip, memory, OS, Python). With
    expect_commit, every session of every run of that arm ran at a commit starting with the given SHA. Returns a
    summary; raises SystemExit listing every violation."""
    errors, summary, ref = [], {}, None
    for arm, runs in arm_runs.items():
        seen = set()
        for r in runs:
            hp = r / "run.json"
            if not hp.exists():
                errors.append(f"{arm}: {r.name}: no run.json")
                continue
            h = json.loads(hp.read_text())
            cfg = h["config"]
            q, pol = h.get("quant", "fp32"), cfg["policy_path"]
            seen.add((q, pol))
            sessions = h.get("sessions", [])
            if any(sess["git"].get("dirty_code") for sess in sessions):
                errors.append(f"{arm}: {r.name}: a session ran with uncommitted outcome code")
            commits = sorted({sess["git"]["commit"][:10] for sess in sessions})
            mach = dict(h.get("machine") or {})
            os_name = mach.pop("os", None) if allow_os_change else mach.get("os")
            key = ({k: cfg.get(k) for k in SAME_CONFIG}, h.get("versions"), mach)
            if ref is None:
                ref = (r.name, key)
            elif key != ref[1]:
                errors.append(f"{arm}: {r.name}: task settings, versions or machine differ from {ref[0]}")
            if expect_quant and arm in expect_quant and q != expect_quant[arm]:
                errors.append(f"{arm}: {r.name}: quant {q}, expected {expect_quant[arm]}")
            if expect_commit and arm in expect_commit and any(
                    not sess["git"]["commit"].startswith(expect_commit[arm]) for sess in sessions):
                errors.append(f"{arm}: {r.name}: commits {commits}, expected {expect_commit[arm]}")
            if expect_policy and arm in expect_policy and Path(pol) != Path(expect_policy[arm]).expanduser():
                errors.append(f"{arm}: {r.name}: policy {pol}, expected {expect_policy[arm]}")
            summary[r.name] = {"arm": arm, "quant": q, "policy_path": pol, "commits": commits,
                               "sessions": len(sessions), "os": os_name}
        if len(seen) > 1:
            errors.append(f"{arm}: runs disagree on (quant, policy): {sorted(seen)}")
    if errors:
        raise SystemExit("run.json checks failed:\n  " + "\n  ".join(errors))
    return summary


# --- the pre-registered tables -----------------------------------------------------------------------------
def decide(r: dict, alpha: float = 0.05) -> dict:
    """The pre-registered reading of one test (PREREG.md section 5), computed, not left to hand work."""
    if not r.get("blocks"):
        return {"verdict": "no data"}
    ls = r.get("logit_sensitivity", {})
    b = ls.get("log_ratio_of_odds_ratios") if ls.get("estimable") else ls.get("interaction_diverges")
    sign = (r["delta"] > 0) - (r["delta"] < 0)
    flags = {
        "significant": bool(r.get("p_holm", 1.0) < alpha),
        "logit_sign_agrees": b is not None and sign != 0 and ((b > 0) - (b < 0)) == sign,
        "logit_estimable": bool(ls.get("estimable")),
        # the quantised arm already succeeds at the stock view no more often than the control does under the shift
        "floor": bool(r["quantised"]["stock"]["rate"] <= np.mean([v["rate"] for k, v in r["control"].items()
                                                                  if k not in ("stock", "drop")])),
        "differs_at_stock": bool(r["stock_difference"]["p_signflip_layouts"] < alpha),
    }
    if not flags["significant"] or sign == 0:
        verdict = "not significant"
    elif not flags["logit_sign_agrees"]:
        verdict = "significant in points, but the logit-scale estimate disagrees in sign or is not estimable: " \
                  "the direction depends on the scale; no claim"
    elif sign < 0:
        verdict = "supported: the compared arm loses more under the shift than its control"
    elif flags["floor"]:
        verdict = "floor: the compared arm loses less, but it has little left to lose; not read as robustness"
    else:
        verdict = "opposite: the compared arm loses less under the shift than its control"
    if flags["differs_at_stock"] and flags["significant"]:
        verdict += " (the arms also differ at the stock view, so the size in points depends on the scale)"
    lo, hi = r["delta_ci95_cluster_bootstrap"]
    return flags | {"verdict": verdict, "extra_drop_excluded_beyond_pts": 100 * lo, "ci95_pts": [100 * lo, 100 * hi]}


def run_family(arms: dict[str, dict], tests: list[tuple[str, str, str, str, list[float]]], seed: int = 0,
               optional: set[str] = frozenset()) -> dict:
    """tests: (label, control arm, compared arm, factor, shift levels). One Holm family over all of them. A test
    with no complete block is an error unless its label is in `optional` (then it leaves the family and is listed
    with blocks = 0), so a typo cannot quietly shrink the family."""
    labels = [t[0] for t in tests]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"duplicate test labels: {labels}")
    rows = {}
    for label, ctrl, arm, factor, shift in tests:
        r = interaction(arms[ctrl], arms[arm], factor, shift, seed=seed)
        if not r.get("blocks") and label not in optional:
            raise SystemExit(f"{label}: no complete block for {ctrl} -> {arm} on {factor} {shift}")
        r.update({"control_arm": ctrl, "arm": arm})
        if r.get("blocks"):
            r["logit_sensitivity"] = logit_interaction(arms[ctrl], arms[arm], factor, shift)
        rows[label] = r
    named = [n for n in rows if rows[n].get("blocks")]
    for n, p in zip(named, holm([rows[n]["p_signflip_layouts"] for n in named])):
        rows[n]["p_holm"] = p
    for n in rows:
        rows[n]["decision"] = decide(rows[n])
    return {"family": list(rows), "holm_over": named, "tests": rows}


def parse_test(spec: str) -> tuple[str, str, str, str, list[float]]:
    """LABEL=CONTROL:ARM:FACTOR:S1[,S2...], e.g. H1a=fp32:int8:camera:20,30"""
    label, rest = spec.split("=", 1)
    ctrl, arm, factor, shifts = rest.split(":")
    return label, ctrl, arm, factor, [float(x) for x in shifts.split(",")]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", default=[], help="NAME=RUN_ID[,RUN_ID...]")
    ap.add_argument("--quant", action="append", default=[], help="NAME=ARM: every run of NAME must have this quant")
    ap.add_argument("--policy", action="append", default=[], help="NAME=PATH: every run of NAME used this policy")
    ap.add_argument("--commit", action="append", default=[], help="NAME=SHA: every session of NAME ran at this commit")
    ap.add_argument("--allow-os-change", action="store_true",
                    help="PREREG section 11: compare the machine record without the macOS version (each run's is listed)")
    ap.add_argument("--floor-stop", action="append", default=[],
                    help="ARM stopped early by the floor stop (PREREG section 10): its tests are marked floor_stop")
    ap.add_argument("--test", action="append", default=[],
                    help="LABEL=CONTROL:ARM:FACTOR:S1[,S2..]; Holm runs over every --test of one call")
    ap.add_argument("--optional", action="append", default=[],
                    help="LABEL of a test allowed to have no data (it then leaves the Holm family)")
    ap.add_argument("--allow-missing", action="store_true",
                    help="leave out named runs that were never started or never wrote run.json; they are listed in "
                         "the output under missing_runs. An arm left with no run has no blocks (see --optional)")
    ap.add_argument("--runs-dir", type=Path, default=Path.home() / "vla-atlas-data" / "runs")
    ap.add_argument("--repro", nargs=2, metavar=("RUN_A", "RUN_B"))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.repro:
        r = repro(a.runs_dir / a.repro[0], a.runs_dir / a.repro[1])
        print(json.dumps(r, indent=2))
        if r["pass"] is False:
            raise SystemExit(1)
        return
    arm_runs = {}
    for spec in a.arm:
        name, runs = spec.split("=", 1)
        if name in arm_runs:
            raise SystemExit(f"--arm {name} given twice")
        arm_runs[name] = [a.runs_dir / rid for rid in runs.split(",")]
    missing = {name: [r.name for r in runs if not (r / "run.json").exists()] for name, runs in arm_runs.items()}
    missing = {k: v for k, v in missing.items() if v}
    if missing:
        if not a.allow_missing:
            raise SystemExit(f"runs not found: {missing}")
        print(f"left out, never started or never wrote run.json: {missing}", file=sys.stderr)
        arm_runs = {k: [r for r in v if (r / "run.json").exists()] for k, v in arm_runs.items()}
    expect_quant = dict(x.split("=", 1) for x in a.quant)
    expect_policy = dict(x.split("=", 1) for x in a.policy)
    expect_commit = dict(x.split("=", 1) for x in a.commit)
    for opt, names in (("--quant", expect_quant), ("--policy", expect_policy), ("--commit", expect_commit),
                       ("--floor-stop", a.floor_stop)):
        unknown = [n for n in names if n not in arm_runs]
        if unknown:
            raise SystemExit(f"{opt} names no --arm: {unknown}")
    for name, sha in expect_commit.items():
        if not re.fullmatch(r"[0-9a-f]{7,40}", sha):
            raise SystemExit(f"--commit {name}={sha!r}: not a commit SHA (7 to 40 hex digits)")
    checked = check_runs(arm_runs, expect_quant, expect_policy, expect_commit, a.allow_os_change)
    arms = {name: load_arm([r.name for r in runs], a.runs_dir, name) for name, runs in arm_runs.items()}
    tests = [parse_test(t) for t in a.test]
    if not tests:
        raise SystemExit("give at least one --test")
    for _, ctrl, arm, factor, _ in tests:
        if ctrl not in arms or arm not in arms:
            raise SystemExit(f"--test names an arm without --arm: {ctrl} or {arm}")
        if factor not in FACTORS:
            raise SystemExit(f"unknown factor {factor}")
    out = run_family(arms, tests, optional=set(a.optional)) | {"runs": checked, "missing_runs": missing}
    for r in out["tests"].values():
        r["decision"]["floor_stop"] = r.get("arm") in a.floor_stop or r.get("control_arm") in a.floor_stop
    text = json.dumps(out, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
