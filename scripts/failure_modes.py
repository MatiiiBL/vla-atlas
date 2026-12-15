"""Failure categories for LIBERO-Spatial task 0 episodes, from what every run already records, and the
category-level version of the quantisation x shift interaction (paper/quantization-robustness/PREREG_EXTENSION.md,
proposal E1). Deterministic: the same poses.npy always gives the same category.

Inputs per episode (written by atlas/sweep.py since the first atlas run): poses.npy, float32 (T+1, nbody, 7),
every body's world position and quaternion at reset and after every step; meta.json / episodes.jsonl for the
outcome. Body names come from the run's scene/scene.json (the default list below is task 0's scene).

Signals:
  eef(t)       position of body gripper0_eef
  width(t)     distance between gripper0_finger_joint1_tip and gripper0_finger_joint2_tip (open ~0.097 m,
               closed ~0.018-0.024 m)
  lifted(o)    o's origin stays >= LIFT_M above its height at reset for >= LIFT_STEPS consecutive steps (a carry,
               not a bowl tipped or bumped for a moment)
  close event  a step t with width(t) < CLOSED_W and width(t-1) >= CLOSED_W
  reach(o, t)  horizontal distance eef(t) to o's origin <= REACH_XY and REACH_DZ_LO <= eef_z(t) - z_o(t) <= REACH_DZ_HI

Category of a failed episode, first rule that applies:
  lift_no_place  the target bowl (akita_black_bowl_1) was lifted (and the task did not succeed): a failure after
                 the lift, in transport or placement. Split, descriptively, by where the bowl is at the end:
                 held (still >= LIFT_M up), on_plate (resting within PLATE_XY of the plate's origin, but not
                 meeting LIBERO's On, which needs it within 3 cm of the plate's centre), elsewhere
  wrong_object   a non-target movable object (the other bowl, the ramekin, the cookies) was lifted, or the first
                 close event in reach of any movable object is nearest a non-target one
  grasp_miss     some close event is in reach of the target bowl
  freeze         over the last FREEZE_STEPS steps the end effector stays within FREEZE_M of its mean position
  drift          everything else (the arm keeps moving and never closes in reach of the target)
The last four are failures before any lift of the target ("no_lift"). A successful episode is "success".
`stalled` (the freeze condition) is also reported for every failure.

The thresholds come from scene geometry and from the stock policy's earlier runs (camera1-5x20x2,
camera2-7x20x2-fresh, lighting2-5x4x8, lighting3-3x20x3; already analysed, in no test of the study), set before
any episode of the study was recorded: successful grasps close 0.035-0.089 m from the bowl's origin and
0.004-0.048 m above it, and lift it at least 0.037 m; near-miss closures of failed grasps fall up to 0.132 m from
the origin; a fully closed gripper is 0.018 m wide. Version 2 (after review): REACH_XY 0.10 -> 0.14 (near misses
had been labelled drift or freeze) and LIFT_STEPS added (tipped bowls had been labelled lift_no_place).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_quant as Q  # noqa: E402

TARGET = "akita_black_bowl_1_main"
DISTRACTORS = ("akita_black_bowl_2_main", "glazed_rim_porcelain_ramekin_1_main", "cookies_1_main")
EEF, TIP1, TIP2 = "gripper0_eef", "gripper0_finger_joint1_tip", "gripper0_finger_joint2_tip"
CATEGORIES = ("lift_no_place", "wrong_object", "grasp_miss", "freeze", "drift")

LIFT_M = 0.02
LIFT_STEPS = 10
CLOSED_W = 0.06
REACH_XY = 0.14
PLATE_XY = 0.10
REACH_DZ_LO, REACH_DZ_HI = -0.03, 0.10
FREEZE_STEPS, FREEZE_M = 100, 0.04

DEFAULT_BODIES = [
    "world", "table", "robot0_base", "robot0_link0", "robot0_link1", "robot0_link2", "robot0_link3",
    "robot0_link4", "robot0_link5", "robot0_link6", "robot0_link7", "robot0_right_hand", "gripper0_right_gripper",
    "gripper0_eef", "gripper0_leftfinger", "gripper0_finger_joint1_tip", "gripper0_rightfinger",
    "gripper0_finger_joint2_tip", "mount0_base", "mount0_controller_box", "mount0_pedestal_feet", "mount0_torso",
    "mount0_pedestal", "akita_black_bowl_1_main", "akita_black_bowl_2_main", "cookies_1_main",
    "glazed_rim_porcelain_ramekin_1_main", "plate_1_main", "wooden_cabinet_1_main", "wooden_cabinet_1_base",
    "wooden_cabinet_1_cabinet_top", "wooden_cabinet_1_cabinet_middle", "wooden_cabinet_1_cabinet_bottom",
    "flat_stove_1_main", "flat_stove_1_base", "flat_stove_1_burner", "flat_stove_1_burner_plate",
    "flat_stove_1_button"]


def classify(poses: np.ndarray, bodies: list[str], success: bool) -> dict:
    """poses: (T+1, nbody, 7). Returns {"category", "phase", "lift_outcome", "stalled", "close_events",
    "first_close_near", "lift": {object: metres of the highest rise}, "lifted": {object: bool}}."""
    if poses.ndim != 3 or poses.shape[1] != len(bodies) or poses.shape[2] != 7:
        raise ValueError(f"poses shape {poses.shape} does not match {len(bodies)} bodies")
    ix = {n: i for i, n in enumerate(bodies)}
    pos = poses[:, :, :3].astype(np.float64)
    eef = pos[:, ix[EEF]]
    width = np.linalg.norm(pos[:, ix[TIP1]] - pos[:, ix[TIP2]], axis=1)
    movable = (TARGET, *DISTRACTORS)
    lift = {o: float(np.max(pos[:, ix[o], 2] - pos[0, ix[o], 2])) for o in movable}

    def sustained(o: str) -> bool:
        up = (pos[:, ix[o], 2] - pos[0, ix[o], 2]) >= LIFT_M
        run = best = 0
        for u in up:
            run = run + 1 if u else 0
            best = max(best, run)
        return best >= LIFT_STEPS

    lifted = {o: sustained(o) for o in movable}
    closes = [int(t) for t in np.nonzero((width[1:] < CLOSED_W) & (width[:-1] >= CLOSED_W))[0] + 1]

    def in_reach(o: str, t: int) -> float | None:
        p = pos[t, ix[o]]
        dxy = float(np.linalg.norm(eef[t, :2] - p[:2]))
        dz = float(eef[t, 2] - p[2])
        return dxy if dxy <= REACH_XY and REACH_DZ_LO <= dz <= REACH_DZ_HI else None

    first_near = None
    for t in closes:
        near = {o: d for o in movable if (d := in_reach(o, t)) is not None}
        if near:
            first_near = min(near, key=near.get)
            break
    tail = eef[-FREEZE_STEPS:]
    stalled = bool(len(eef) > FREEZE_STEPS and np.max(np.linalg.norm(tail - tail.mean(0), axis=1)) <= FREEZE_M)
    if success:
        cat = "success"
    elif lifted[TARGET]:
        cat = "lift_no_place"
    elif any(lifted[o] for o in DISTRACTORS) or (first_near is not None and first_near != TARGET):
        cat = "wrong_object"
    elif any(in_reach(TARGET, t) is not None for t in closes):
        cat = "grasp_miss"
    elif stalled:
        cat = "freeze"
    else:
        cat = "drift"
    lift_outcome = None
    if cat == "lift_no_place":
        end = pos[-1, ix[TARGET]]
        if end[2] - pos[0, ix[TARGET], 2] >= LIFT_M:
            lift_outcome = "held"
        elif "plate_1_main" in ix and np.linalg.norm(end[:2] - pos[-1, ix["plate_1_main"], :2]) <= PLATE_XY:
            lift_outcome = "on_plate"
        else:
            lift_outcome = "elsewhere"
    phase = "success" if cat == "success" else "lift_no_place" if cat == "lift_no_place" else "no_lift"
    return {"category": cat, "phase": phase, "lift_outcome": lift_outcome, "stalled": stalled,
            "close_events": len(closes), "first_close_near": first_near,
            "lift": {o: round(v, 4) for o, v in lift.items()}, "lifted": lifted}


def run_bodies(run_dir: Path) -> list[str]:
    scene = run_dir / "scene" / "scene.json"
    if scene.exists():
        return [b["name"] for b in json.loads(scene.read_text())["bodies"]]
    return DEFAULT_BODIES


def classify_run(run_dir: Path) -> dict[tuple, dict]:
    """{cell key (as analyze_quant.cells): classification + episode_id} for every episode of one run."""
    bodies = run_bodies(run_dir)
    out = {}
    for key, e in Q.cells(Q.read_episodes(run_dir), str(run_dir)).items():
        poses = np.load(run_dir / "episodes" / e["episode_id"] / "poses.npy")
        out[key] = classify(poses, bodies, bool(e["success"])) | {"episode_id": e["episode_id"]}
    return out


def load_categories(run_dirs: list[Path], label: str, field: str = "category") -> dict[tuple, str]:
    """Cell -> category (or "phase": success / lift_no_place / no_lift) over several runs; a cell recorded twice
    must get the same label."""
    out: dict[tuple, str] = {}
    for rd in run_dirs:
        for k, c in classify_run(rd).items():
            if k in out and out[k] != c[field]:
                raise ValueError(f"{label}: cell {k} classified {out[k]} and {c[field]}: determinism broken")
            out[k] = c[field]
    return out


def indicator(cats: dict[tuple, str], category: str) -> dict[tuple, bool]:
    return {k: c == category for k, c in cats.items()}


def category_family(cats: dict[str, dict[tuple, str]], tests: list[tuple[str, str, str, str, list[float]]],
                    categories: tuple[str, ...] = CATEGORIES, seed: int = 0) -> dict:
    """One Holm family over every (test, category). For a category c, Delta_c = [rate_c(shift) - rate_c(stock)]
    of the compared arm minus the same for the control, over complete blocks, rates over all episodes (so the
    Delta_c of the five categories sum to minus the success interaction). Positive = the compared arm gains more
    of that failure under the shift. Same sign-flip p and bootstrap interval as the primary test."""
    rows = {}
    for label, ctrl, arm, factor, shift in tests:
        for c in categories:
            r = Q.interaction(indicator(cats[ctrl], c), indicator(cats[arm], c), factor, shift, seed=seed)
            rows[f"{label}:{c}"] = r | {"control_arm": ctrl, "arm": arm, "category": c}
    named = [n for n in rows if rows[n].get("blocks")]
    for n, p in zip(named, Q.holm([rows[n]["p_signflip_layouts"] for n in named])):
        rows[n]["p_holm"] = p
    for n, r in rows.items():
        if not r.get("blocks"):
            r["decision"] = "no data"
        elif r["p_holm"] < 0.05:
            r["decision"] = (f"more {r['category']} under the shift in {r['arm']} than in {r['control_arm']}"
                             if r["delta"] > 0 else
                             f"less {r['category']} under the shift in {r['arm']} than in {r['control_arm']}")
        else:
            r["decision"] = "not significant"
    return {"family": list(rows), "holm_over": named, "tests": rows}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", default=[], help="NAME=RUN_ID[,RUN_ID...]")
    ap.add_argument("--test", action="append", default=[], help="LABEL=CONTROL:ARM:FACTOR:S1[,S2..]")
    ap.add_argument("--runs-dir", type=Path, default=Path.home() / "vla-atlas-data" / "runs")
    ap.add_argument("--allow-missing", action="store_true", help="leave out runs without run.json (listed)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    arm_runs, missing = {}, {}
    for spec in a.arm:
        name, runs = spec.split("=", 1)
        if name in arm_runs:
            raise SystemExit(f"--arm {name} given twice")
        paths = [a.runs_dir / r for r in runs.split(",")]
        gone = [p.name for p in paths if not (p / "run.json").exists()]
        if gone and not a.allow_missing:
            raise SystemExit(f"runs not found: {gone}")
        missing[name] = gone
        arm_runs[name] = [p for p in paths if (p / "run.json").exists()]
    tests = [Q.parse_test(t) for t in a.test]
    labels = [t[0] for t in tests]
    if not tests or len(set(labels)) != len(labels):
        raise SystemExit("give one or more --test with distinct labels")
    for _, ctrl, arm, _, _ in tests:
        if ctrl not in arm_runs or arm not in arm_runs:
            raise SystemExit(f"--test names an arm without --arm: {ctrl} or {arm}")
    cats = {name: load_categories(runs, name) for name, runs in arm_runs.items()}
    out = category_family(cats, tests) | {"missing_runs": {k: v for k, v in missing.items() if v},
                                          "thresholds": {"LIFT_M": LIFT_M, "LIFT_STEPS": LIFT_STEPS,
                                                         "CLOSED_W": CLOSED_W, "PLATE_XY": PLATE_XY,
                                                         "REACH_XY": REACH_XY,
                                                         "REACH_DZ": [REACH_DZ_LO, REACH_DZ_HI],
                                                         "FREEZE_STEPS": FREEZE_STEPS, "FREEZE_M": FREEZE_M}}
    text = json.dumps(out, indent=2, default=str)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
