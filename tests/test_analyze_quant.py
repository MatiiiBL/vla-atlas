"""The pre-registered quantisation x shift analysis (scripts/analyze_quant.py, paper/quantization-robustness/PREREG.md)
on synthetic episodes, checked against independent references: brute-force sign-flip enumeration in exact
arithmetic, hand-computed contrasts, brute-force conditional likelihoods, and textbook Holm examples.

Light: numpy and scipy only (no torch, no simulator).

  python -m pytest tests/test_analyze_quant.py -q
"""
import itertools
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_quant as Q  # noqa: E402


# --- synthetic episodes --------------------------------------------------------------------------------------
def ep(factor, level, init, seed, success, n_steps=None):
    return {"episode_id": f"{factor}-{level:g}_init{init:02d}_s{seed}", "factor": factor, "level": float(level),
            "init_state": init, "seed": seed, "success": bool(success),
            "n_steps": n_steps if n_steps is not None else (80 if success else 280)}


def arm_from(table):
    """table: {(level, init, seed): success} on the camera factor -> the cells dict analyze_quant uses."""
    return {k: bool(e["success"]) for k, e in Q.cells([ep("camera", lv, i, s, y) for (lv, i, s), y in table.items()]).items()}


def grid(fn, inits=range(6), seeds=(0,), levels=(0.0, 20.0, 30.0)):
    return {(lv, i, s): fn(lv, i, s) for lv in levels for i in inits for s in seeds}


def ref_signflip_p(values) -> float:
    vals = [Fraction(int(v)) for v in values]
    obs = abs(sum(vals))
    hits = sum(abs(sum(s * v for s, v in zip(signs, vals))) >= obs
               for signs in itertools.product((1, -1), repeat=len(vals)))
    return hits / 2 ** len(vals)


# --- the sign-flip p --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("t", [[3, -1, 2, 0, 1], [0, 0, 0], [-2, -2, -1, -4, 0, 1, -3], [1], [5, -5],
                               [4, -3, 2, 2, -1, 0, 3, 1, -2, 4, 2, 1]])
def test_signflip_exact_matches_enumeration(t):
    p, method = Q.signflip_p(np.array(t))
    assert method == "exact"
    assert p == pytest.approx(ref_signflip_p(t), abs=1e-12)


def test_signflip_forty_layouts_close_to_monte_carlo():
    rng = np.random.default_rng(1)
    t = rng.integers(-4, 3, size=40)
    exact, _ = Q.signflip_p(t)
    signs = rng.choice([-1, 1], size=(400_000, 40))
    mc = np.mean(np.abs(signs @ t) >= abs(t.sum()))
    assert abs(mc - exact) < 0.003


def test_signflip_smallest_p_with_n_layouts():
    # all layouts the same sign: p = 2 / 2^n, so 5 layouts cannot reach .05 and 6 can
    assert Q.signflip_p(np.array([-1] * 5))[0] == pytest.approx(2 / 32)
    assert Q.signflip_p(np.array([-1] * 6))[0] == pytest.approx(2 / 64)
    assert Q.signflip_p(np.array([-1] * 40))[0] == pytest.approx(2 / 2 ** 40)


# --- the contrast ---------------------------------------------------------------------------------------------
def test_contrast_by_hand():
    # layout 0: control 1,1,1 -> drop 0; quantised 1,0,0 -> drop -1; d = (0+0) - (1+1) - 2(1-1) = -2
    # layout 1: control 1,0,1; quantised 0,0,0: d = (0-0)+(0-1) - 2(0-1) = 1
    # layout 2: identical arms: d = 0
    ctrl = arm_from({(0.0, 0, 0): 1, (20.0, 0, 0): 1, (30.0, 0, 0): 1,
                     (0.0, 1, 0): 1, (20.0, 1, 0): 0, (30.0, 1, 0): 1,
                     (0.0, 2, 0): 0, (20.0, 2, 0): 1, (30.0, 2, 0): 0})
    quant = arm_from({(0.0, 0, 0): 1, (20.0, 0, 0): 0, (30.0, 0, 0): 0,
                      (0.0, 1, 0): 0, (20.0, 1, 0): 0, (30.0, 1, 0): 0,
                      (0.0, 2, 0): 0, (20.0, 2, 0): 1, (30.0, 2, 0): 0})
    r = Q.interaction(ctrl, quant, "camera", [20, 30])
    assert r["T_by_layout"] == {0: -2, 1: 1, 2: 0}
    assert r["blocks"] == 3 and r["layouts"] == 3
    assert r["delta"] == pytest.approx(-1 / 6)  # sum d / (k n) = -1 / (2 * 3)
    # the same number from the rates: drop_q - drop_f
    assert r["quantised"]["drop"] - r["control"]["drop"] == pytest.approx(r["delta"])
    assert (r["layouts_more_drop"], r["layouts_less_drop"], r["layouts_tied"]) == (1, 1, 1)
    assert r["p_signflip_layouts"] == pytest.approx(ref_signflip_p([-2, 1, 0]))


def test_identical_arms_give_zero_and_p_one():
    rng = np.random.default_rng(3)
    t = grid(lambda lv, i, s: rng.random() < 0.5, inits=range(10), seeds=(0, 1))
    a = arm_from(t)
    r = Q.interaction(a, a, "camera", [20, 30])
    assert r["delta"] == 0 and r["p_signflip_layouts"] == 1.0
    assert r["delta_ci95_cluster_bootstrap"] == [0.0, 0.0]


def test_swapping_arms_negates_the_estimate():
    rng = np.random.default_rng(4)
    a = arm_from(grid(lambda lv, i, s: rng.random() < 0.6, inits=range(8), seeds=(0, 1)))
    b = arm_from(grid(lambda lv, i, s: rng.random() < 0.4, inits=range(8), seeds=(0, 1)))
    r1, r2 = Q.interaction(a, b, "camera", [20, 30]), Q.interaction(b, a, "camera", [20, 30])
    assert r1["delta"] == pytest.approx(-r2["delta"])
    assert r1["T_by_layout"] == {i: -v for i, v in r2["T_by_layout"].items()}
    assert r1["p_signflip_layouts"] == pytest.approx(r2["p_signflip_layouts"])


def test_strong_amplification_is_detected():
    # control: succeeds everywhere; quantised: succeeds at stock, fails at both shifted views, on 8 layouts
    ctrl = arm_from(grid(lambda lv, i, s: True, inits=range(8)))
    quant = arm_from(grid(lambda lv, i, s: lv == 0.0, inits=range(8)))
    r = Q.interaction(ctrl, quant, "camera", [20, 30])
    assert r["delta"] == pytest.approx(-1.0)
    assert r["p_signflip_layouts"] == pytest.approx(2 / 2 ** 8)
    assert r["layouts_more_drop"] == 8
    assert r["delta_ci95_cluster_bootstrap"] == [-1.0, -1.0]


def test_a_main_effect_alone_is_not_an_interaction():
    # quantised arm loses every success at every level on half the layouts: the same loss at stock and under the
    # shift, so d = 0 on every block
    ctrl = arm_from(grid(lambda lv, i, s: True, inits=range(8)))
    quant = arm_from(grid(lambda lv, i, s: i % 2 == 0, inits=range(8)))
    r = Q.interaction(ctrl, quant, "camera", [20, 30])
    assert r["delta"] == 0 and r["p_signflip_layouts"] == 1.0


def test_single_shift_level():
    ctrl = arm_from(grid(lambda lv, i, s: True, inits=range(6), levels=(0.0, 30.0)))
    quant = arm_from(grid(lambda lv, i, s: not (lv == 30.0 and i < 3), inits=range(6), levels=(0.0, 30.0)))
    r = Q.interaction(ctrl, quant, "camera", [30])
    assert r["delta"] == pytest.approx(-0.5)
    assert r["T_by_layout"] == {0: -1, 1: -1, 2: -1, 3: 0, 4: 0, 5: 0}


def test_incomplete_blocks_are_left_out():
    t = grid(lambda lv, i, s: True, inits=range(4), seeds=(0, 1))
    ctrl = arm_from(t)
    q = dict(t)
    del q[(30.0, 2, 1)]  # quantised arm lacks one shifted episode of block (2, 1)
    quant = arm_from(q)
    assert Q.complete_blocks(ctrl, quant, Q.shift_keys("camera", [20, 30])) == \
        [(i, s) for i in range(4) for s in (0, 1) if (i, s) != (2, 1)]
    assert Q.interaction(ctrl, quant, "camera", [20, 30])["blocks"] == 7


def test_stock_shift_level_is_rejected():
    with pytest.raises(ValueError):
        Q.shift_keys("camera", [0.0, 30.0])
    with pytest.raises(ValueError):
        Q.shift_keys("lighting", [1.0])


def test_blocks_must_be_paired_on_seed():
    # same layouts, different seeds: nothing is paired
    ctrl = arm_from(grid(lambda lv, i, s: True, inits=range(4), seeds=(0,)))
    quant = arm_from(grid(lambda lv, i, s: True, inits=range(4), seeds=(1,)))
    assert Q.interaction(ctrl, quant, "camera", [20, 30]) == {"blocks": 0, "layouts": 0}


# --- cells: stock shared across factors, duplicates must agree ------------------------------------------------
def test_stock_cells_are_shared_across_factors():
    eps = [ep("camera", 0.0, 3, 7, True, 90), ep("lighting", 1.0, 3, 7, True, 90),
           ep("lighting", 1.6, 3, 7, False), ep("camera", 30.0, 3, 7, False)]
    cs = Q.cells(eps)
    assert set(cs) == {("stock", 3, 7), (("lighting", 1.6), 3, 7), (("camera", 30.0), 3, 7)}


def test_conflicting_duplicates_raise():
    with pytest.raises(ValueError, match="determinism"):
        Q.cells([ep("camera", 0.0, 3, 7, True, 90), ep("lighting", 1.0, 3, 7, False)])
    with pytest.raises(ValueError, match="determinism"):  # same outcome, different length
        Q.cells([ep("camera", 30.0, 3, 7, True, 90), ep("camera", 30.0, 3, 7, True, 91)])


def test_lighting_analysis_uses_camera_stock():
    # lighting runs that skip 1.0 borrow the stock cell from the camera run of the same arm
    ctrl_eps = [ep("camera", 0.0, i, 0, True) for i in range(6)] + \
               [ep("lighting", lv, i, 0, True) for lv in (0.15, 1.6) for i in range(6)]
    quant_eps = [ep("camera", 0.0, i, 0, True) for i in range(6)] + \
                [ep("lighting", lv, i, 0, lv == 0.15) for lv in (0.15, 1.6) for i in range(6)]
    to = lambda es: {k: bool(e["success"]) for k, e in Q.cells(es).items()}  # noqa: E731
    r = Q.interaction(to(ctrl_eps), to(quant_eps), "lighting", [0.15, 1.6])
    assert r["blocks"] == 6 and r["delta"] == pytest.approx(-0.5)


# --- Holm -----------------------------------------------------------------------------------------------------
def test_holm_textbook():
    assert Q.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert Q.holm([0.02, 0.03]) == pytest.approx([0.04, 0.04])
    assert Q.holm([0.5]) == [0.5]


# --- conditional logit ----------------------------------------------------------------------------------------
def brute_stratum_ll(x, y, beta):
    k = int(y.sum())
    num = float(x[y == 1].sum(0) @ beta)
    den = sum(math.exp(float(x[list(S)].sum(0) @ beta)) for S in itertools.combinations(range(len(y)), k))
    return num - math.log(den)


def test_stratum_matches_brute_force():
    rng = np.random.default_rng(5)
    for _ in range(20):
        n = int(rng.integers(2, 9))
        x = rng.integers(0, 2, size=(n, 3)).astype(float)
        y = rng.integers(0, 2, size=n)
        if y.sum() in (0, n):
            continue
        beta = rng.normal(size=3)
        ll, score, info = Q._stratum(x, y, beta)
        assert ll == pytest.approx(brute_stratum_ll(x, y, beta), abs=1e-9)
        eps = 1e-5
        num_grad = [(brute_stratum_ll(x, y, beta + eps * e) - brute_stratum_ll(x, y, beta - eps * e)) / (2 * eps)
                    for e in np.eye(3)]
        assert score == pytest.approx(num_grad, abs=1e-6)
        num_hess = np.array([[(brute_stratum_ll(x, y, beta + eps * (ei + ej)) - brute_stratum_ll(x, y, beta + eps * (ei - ej))
                               - brute_stratum_ll(x, y, beta - eps * (ei - ej)) + brute_stratum_ll(x, y, beta - eps * (ei + ej)))
                              / (4 * eps * eps) for ej in np.eye(3)] for ei in np.eye(3)])
        assert -info == pytest.approx(num_hess, abs=1e-4)


def test_clogit_matches_direct_maximisation():
    rng = np.random.default_rng(6)
    true = np.array([-0.3, -1.0, -0.8])
    strata, clusters = [], []
    for layout in range(30):
        a = rng.normal(0.5, 1.5)
        for s in range(2):
            rows = np.array([[q, sh, q * sh] for q in (0, 1) for sh in (0, 1, 1)], float)
            y = (rng.random(len(rows)) < 1 / (1 + np.exp(-(a + rows @ true)))).astype(int)
            strata.append((rows, y))
            clusters.append(layout)
    fit = Q.clogit(strata, clusters)
    assert fit["estimable"]
    nll = lambda b: -sum(brute_stratum_ll(x, y, b) for x, y in strata if 0 < y.sum() < len(y))  # noqa: E731
    direct = minimize(nll, np.zeros(3), method="BFGS").x
    assert fit["beta"] == pytest.approx(direct, abs=1e-4)
    assert all(se > 0 for se in fit["se_cluster"])


def test_clogit_reports_separation():
    # the quantised arm fails at every shifted view and succeeds everywhere else: the interaction is infinite
    strata = []
    for layout in range(6):
        rows = np.array([[q, sh, q * sh] for q in (0, 1) for sh in (0, 1, 1)], float)
        y = np.array([1, 1, 0, 1, 0, 0]) if layout % 2 else np.array([1, 0, 1, 1, 0, 0])
        strata.append((rows, y))
    fit = Q.clogit(strata, list(range(6)))
    assert fit["estimable"] is False and fit["reason"] == "separation"
    assert fit["beta_at_stop"][2] < -10  # it was running toward -inf in the interaction


# --- files and the command line -------------------------------------------------------------------------------
VERSIONS = {"lerobot": "0.7.0", "torch": "2.15.0"}


def write_run(root: Path, name: str, eps: list[dict], actions=None, poses=None, quant=None, dirty=False,
              policy="/models/smolvla_libero", versions=None):
    d = root / name
    (d / "episodes").mkdir(parents=True)
    (d / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))
    for e in eps:
        m = d / "episodes" / e["episode_id"]
        m.mkdir()
        acts = actions(e) if actions else [[0.0] * 7] * e["n_steps"]
        (m / "meta.json").write_text(json.dumps(e | {"actions": acts}))
        arr = poses(e) if poses else np.full((e["n_steps"] + 1, 3, 7), e["init_state"], np.float32)
        np.save(m / "poses.npy", arr)
    header = {"config": {"run_id": name, "suite": "libero_spatial", "task_id": 0, "repeat_seed_stride": 1000,
                         "device": "mps", "n_action_steps": None, "observation_size": 360, "max_steps": None,
                         "policy_path": policy},
              "versions": versions or VERSIONS,
              "machine": {"model": "Mac16,12", "chip": "Apple M4", "memory_gb": "16", "os": "macOS 27.2.1"},
              "sessions": [{"git": {"commit": "abc1234567", "dirty_code": dirty}}]}
    if quant:
        header["quant"] = quant
    (d / "run.json").write_text(json.dumps(header))
    return d


def test_main_end_to_end(tmp_path):
    rng = np.random.default_rng(7)
    inits, seeds = range(8), (40000, 41000)
    f = [ep("camera", lv, i, s + i, rng.random() < (0.7 if lv == 0 else 0.4)) for lv in (0.0, 20.0, 30.0)
         for i in inits for s in seeds]
    q8 = [dict(e, success=e["success"] if e["level"] == 0 else e["success"] and rng.random() < 0.5) for e in f]
    q8 = [dict(e, n_steps=80 if e["success"] else 280) for e in q8]
    write_run(tmp_path, "qr-fp32-a", f[: len(f) // 2])
    write_run(tmp_path, "qr-fp32-b", f[len(f) // 2:])
    write_run(tmp_path, "qr-int8", q8, quant="w8a8")
    out = tmp_path / "out.json"
    Q.main(["--arm", "fp32=qr-fp32-a,qr-fp32-b", "--arm", "int8=qr-int8", "--quant", "fp32=fp32", "--quant",
            "int8=w8a8", "--test", "H1a=fp32:int8:camera:20,30", "--runs-dir", str(tmp_path), "--out", str(out)])
    res = json.loads(out.read_text())
    r = res["tests"]["H1a"]
    assert r["blocks"] == 16 and r["layouts"] == 8
    assert r["delta"] <= 0  # the quantised arm only ever loses shifted successes
    assert r["p_holm"] == r["p_signflip_layouts"]  # one test: Holm changes nothing
    assert r["control"]["stock"]["n"] == 16
    assert "logit_sensitivity" in r
    assert r["stock_difference"]["diff"] == 0  # the quantised arm was built to match the control at stock
    assert res["runs"]["qr-int8"]["quant"] == "w8a8" and res["runs"]["qr-fp32-a"]["quant"] == "fp32"


def test_family_holm_and_missing_tests():
    rng = np.random.default_rng(8)
    f = arm_from(grid(lambda lv, i, s: rng.random() < 0.6, inits=range(8), seeds=(0, 1)))
    q8 = arm_from(grid(lambda lv, i, s: rng.random() < 0.5, inits=range(8), seeds=(0, 1)))
    q4 = arm_from(grid(lambda lv, i, s: rng.random() < 0.4, inits=range(8), seeds=(0, 1)))
    empty = arm_from(grid(lambda lv, i, s: True, inits=range(8), seeds=(9,)))  # no seed shared with f
    out = Q.run_family({"fp32": f, "int8": q8, "int4": q4, "render": empty},
                       [("a", "fp32", "int8", "camera", [20.0, 30.0]), ("b", "fp32", "int4", "camera", [20.0, 30.0]),
                        ("c", "fp32", "render", "camera", [20.0, 30.0])], optional={"c"})
    assert out["holm_over"] == ["a", "b"] and out["tests"]["c"]["blocks"] == 0
    ps = [out["tests"][k]["p_signflip_layouts"] for k in ("a", "b")]
    assert [out["tests"][k]["p_holm"] for k in ("a", "b")] == pytest.approx(Q.holm(ps))


def test_main_missing_runs(tmp_path):
    eps = [ep("camera", lv, i, 40000 + i, lv == 0.0 or i % 2 == 0) for lv in (0.0, 20.0, 30.0) for i in range(8)]
    write_run(tmp_path, "ref", eps)
    write_run(tmp_path, "q", eps, quant="w8a8")
    args = ["--arm", "ref=ref,ref-later", "--arm", "q=q", "--test", "H=ref:q:camera:20,30",
            "--runs-dir", str(tmp_path), "--out", str(tmp_path / "o.json")]
    with pytest.raises(SystemExit, match="not found"):
        Q.main(args)
    Q.main(args + ["--allow-missing"])
    assert json.loads((tmp_path / "o.json").read_text())["missing_runs"] == {"ref": ["ref-later"]}
    # a run directory without run.json (a crash while loading) counts as missing; an empty arm has no blocks,
    # which is an error unless the test is optional
    (tmp_path / "q-crashed").mkdir()
    (tmp_path / "q-crashed" / "sweep.log").write_text("loading\n")
    with pytest.raises(SystemExit, match="no complete block"):
        Q.main(["--arm", "ref=ref", "--arm", "q=q-crashed", "--test", "H=ref:q:camera:20,30", "--allow-missing",
                "--runs-dir", str(tmp_path)])
    Q.main(["--arm", "ref=ref", "--arm", "q=q-crashed,q", "--test", "H=ref:q:camera:20,30", "--allow-missing",
            "--floor-stop", "q", "--runs-dir", str(tmp_path), "--out", str(tmp_path / "o2.json")])
    o2 = json.loads((tmp_path / "o2.json").read_text())
    assert o2["missing_runs"] == {"q": ["q-crashed"]} and o2["tests"]["H"]["decision"]["floor_stop"]
    Q.main(["--arm", "ref=ref", "--arm", "q=q-crashed", "--test", "H=ref:q:camera:20,30", "--allow-missing",
            "--optional", "H", "--runs-dir", str(tmp_path), "--out", str(tmp_path / "o3.json")])
    assert json.loads((tmp_path / "o3.json").read_text())["tests"]["H"]["decision"]["verdict"] == "no data"


def test_main_commit_and_names(tmp_path):
    eps = [ep("camera", lv, i, 40000 + i, lv == 0.0 or i % 2 == 0) for lv in (0.0, 20.0, 30.0) for i in range(8)]
    write_run(tmp_path, "ref", eps)
    write_run(tmp_path, "q", eps, quant="w8a8")
    base = ["--arm", "ref=ref", "--arm", "q=q", "--test", "H=ref:q:camera:20,30", "--runs-dir", str(tmp_path)]
    Q.main(base + ["--commit", "q=abc1234"])
    for bad, msg in ((["--commit", "q="], "not a commit SHA"), (["--commit", "q=9c68041"], "expected 9c68041"),
                     (["--commit", "int8=abc1234"], "names no --arm"), (["--floor-stop", "qq"], "names no --arm"),
                     (["--quant", "Q=w8a8"], "names no --arm")):
        with pytest.raises(SystemExit, match=msg):
            Q.main(base + bad)
    # a macOS change between runs fails the check unless allowed (then each run's version is listed)
    h = json.loads((tmp_path / "q" / "run.json").read_text())
    h["machine"]["os"] = "macOS 27.3"
    (tmp_path / "q" / "run.json").write_text(json.dumps(h))
    with pytest.raises(SystemExit, match="machine differ"):
        Q.main(base)
    Q.main(base + ["--allow-os-change", "--out", str(tmp_path / "o.json")])
    assert json.loads((tmp_path / "o.json").read_text())["runs"]["q"]["os"] == "macOS 27.3"


def test_family_rejects_duplicates_and_empty_tests():
    f = arm_from(grid(lambda lv, i, s: True, inits=range(6)))
    q = arm_from(grid(lambda lv, i, s: lv == 0.0, inits=range(6)))
    with pytest.raises(SystemExit, match="duplicate"):
        Q.run_family({"f": f, "q": q}, [("H1", "f", "q", "camera", [20.0, 30.0]), ("H1", "f", "q", "camera", [20.0])])
    with pytest.raises(SystemExit, match="no complete block"):  # a typo: 3 instead of 30
        Q.run_family({"f": f, "q": q}, [("H1a", "f", "q", "camera", [20.0, 3.0])])
    out = Q.run_family({"f": f, "q": q}, [("H1a", "f", "q", "camera", [20.0, 30.0]),
                                          ("H2d", "f", "q", "camera", [20.0, 3.0])], optional={"H2d"})
    assert out["holm_over"] == ["H1a"] and out["tests"]["H2d"]["decision"] == {"verdict": "no data"}


def test_decisions():
    # strong, consistent extra drop on 8 layouts: the logit interaction diverges to -inf (separation), which
    # agrees in sign, so the test is supported
    f = arm_from(grid(lambda lv, i, s: True, inits=range(8), seeds=(0, 1)))
    q = arm_from(grid(lambda lv, i, s: lv == 0.0, inits=range(8), seeds=(0, 1)))
    r = Q.run_family({"f": f, "q": q}, [("t", "f", "q", "camera", [20.0, 30.0])])["tests"]["t"]
    d = r["decision"]
    assert r["logit_sensitivity"]["interaction_diverges"] == -1
    assert d["significant"] and not d["logit_estimable"] and d["logit_sign_agrees"]
    assert d["verdict"].startswith("supported")
    # noisy data with an extra drop: logit estimable and agreeing in sign
    rng = np.random.default_rng(11)
    f = arm_from(grid(lambda lv, i, s: rng.random() < 0.7, inits=range(30), seeds=(0, 1)))
    q = arm_from(grid(lambda lv, i, s: rng.random() < (0.7 if lv == 0.0 else 0.15), inits=range(30), seeds=(0, 1)))
    r = Q.run_family({"f": f, "q": q}, [("t", "f", "q", "camera", [20.0, 30.0])])["tests"]["t"]
    assert r["decision"]["significant"] and r["decision"]["logit_sign_agrees"]
    assert r["decision"]["verdict"].startswith("supported")
    assert r["decision"]["extra_drop_excluded_beyond_pts"] == pytest.approx(100 * r["delta_ci95_cluster_bootstrap"][0])
    # floor: the compared arm fails nearly everywhere; it "loses less" only because it has nothing to lose
    q0 = arm_from(grid(lambda lv, i, s: rng.random() < 0.05, inits=range(30), seeds=(0, 1)))
    f2 = arm_from(grid(lambda lv, i, s: rng.random() < (0.9 if lv == 0.0 else 0.5), inits=range(30), seeds=(0, 1)))
    d = Q.run_family({"f": f2, "q": q0}, [("t", "f", "q", "camera", [20.0, 30.0])])["tests"]["t"]["decision"]
    assert d["floor"] and d["differs_at_stock"]
    assert not d["verdict"].startswith(("supported", "opposite"))


def test_parse_test():
    assert Q.parse_test("H2a=fp32:int8:lighting:0.15,1.6") == ("H2a", "fp32", "int8", "lighting", [0.15, 1.6])


def test_repro_check(tmp_path):
    eps = [ep("camera", lv, i, 20000 + i, i % 2 == 0) for lv in (0.0, 30.0) for i in range(20, 24)]
    a = write_run(tmp_path, "a", eps)
    b = write_run(tmp_path, "b", eps[:5], actions=lambda e: [[0.0] * 7] * e["n_steps"] if e["init_state"] != 21
                  else [[0.001] * 7] * e["n_steps"])
    r = Q.repro(a, b)
    assert r["shared"] == 5 and r["same_outcome"] == 5
    assert r["identical_actions"] == 4 and r["identical_poses"] == 5 and r["pass"]
    c = write_run(tmp_path, "c", eps[:3], poses=lambda e: np.full((e["n_steps"] + 1, 3, 7), 0.5, np.float32))
    r = Q.repro(a, c)
    assert r["identical_poses"] < 3 and r["pass"] is False
    # no shared cell, or a run never recorded: neither pass nor fail
    d = write_run(tmp_path, "d", [ep("camera", 0.0, 45, 50045, True)])
    assert Q.repro(a, d)["pass"] is None and Q.repro(a, d)["shared"] == 0
    assert Q.repro(a, tmp_path / "never")["pass"] is None


def check(tmp_path, **kw):
    eps = [ep("camera", lv, i, 40000 + i, True) for lv in (0.0, 20.0, 30.0) for i in range(3)]
    runs = {"ref": [write_run(tmp_path, "r1", eps)], "int8": [write_run(tmp_path, "q1", eps, quant="w8a8")]}
    for name, (arm, extra) in kw.items():
        runs.setdefault(arm, []).append(write_run(tmp_path, name, eps, **extra))
    return runs


def test_check_runs_accepts_a_clean_design(tmp_path):
    s = Q.check_runs(check(tmp_path), {"ref": "fp32", "int8": "w8a8"}, {"ref": "/models/smolvla_libero"})
    assert s["r1"]["quant"] == "fp32" and s["q1"]["quant"] == "w8a8"


@pytest.mark.parametrize("extra, arm, msg", [
    ({"dirty": True}, "ref", "uncommitted"),
    ({"quant": "w4a8"}, "int8", "disagree"),
    ({"policy": "/elsewhere"}, "ref", "disagree"),
    ({"versions": {"lerobot": "0.7.0", "torch": "2.16.0"}}, "ref", "versions"),
])
def test_check_runs_rejects(tmp_path, extra, arm, msg):
    with pytest.raises(SystemExit, match=msg):
        Q.check_runs(check(tmp_path, r2=(arm, extra)))


def test_check_runs_commit_and_machine(tmp_path):
    runs = check(tmp_path)
    Q.check_runs(runs, expect_commit={"int8": "abc1234"})
    with pytest.raises(SystemExit, match="expected 9c68041"):
        Q.check_runs(runs, expect_commit={"int8": "9c68041"})
    h = json.loads((runs["int8"][0] / "run.json").read_text())
    h["machine"]["os"] = "macOS 27.3"
    (runs["int8"][0] / "run.json").write_text(json.dumps(h))
    with pytest.raises(SystemExit, match="machine differ"):
        Q.check_runs(runs)


def test_check_runs_expected_quant(tmp_path):
    with pytest.raises(SystemExit, match="expected w4g32a8"):
        Q.check_runs(check(tmp_path), {"int8": "w4g32a8"})
