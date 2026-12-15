"""Summarize a closed-loop shield pilot: per arm, success, violations (by contact and by signed distance),
clearance, interventions, binding obstacles, per-step overhead, and the plant tracking gain (monitor arms).

Per-episode safety is recomputed from each episode's safety.npz (so older runs get the current metrics, e.g.
false-zero distances excluded), and the binding obstacles are replayed from the logged policy actions, eef and
meta.json's spheres_est. Read only: writes nothing under the run directory unless --json points there.

  python scripts/safety_pilot_summary.py ~/vla-atlas-data/runs/safety-pilot-2026-12-08

Reads every episodes.jsonl under the directory (one per run: task x arm). Pilot episodes (seed base 59000) are
excluded from any confirmatory analysis.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from atlas.safety import pilot  # noqa: E402
from atlas.safety.pilot import summarize_arms  # noqa: E402


def enrich(r: dict, ep_dir: Path, gains: list) -> dict:
    npz, meta_p = ep_dir / "safety.npz", ep_dir / "meta.json"
    if not (npz.exists() and meta_p.exists()):
        return r
    a = dict(np.load(npz))
    meta = json.loads(meta_p.read_text())
    r = dict(r, safety=pilot.episode_safety({k: v.tolist() for k, v in a.items()}))
    fi = meta.get("factor_info") or {}
    acts = np.asarray(meta.get("actions") or [], float)
    if len(acts) and fi.get("spheres_est") is not None:
        # binding rows are replayed with the gain the run used (1.0 if not recorded)
        r["binding"] = pilot.binding_rows(a["eef"], acts, fi["spheres_est"], fi["obstacles_seen"],
                                          fi["margin"], fi["gamma"], fi.get("gain", 1.0))
        if r.get("safety_mode") == "monitor":
            gains.extend(pilot.tracking_gain(a["eef"], acts).tolist())
    return r


def load(root: Path, gains: list | None = None) -> list[dict]:
    gains = [] if gains is None else gains
    rows = []
    for log in sorted(root.rglob("episodes.jsonl")):
        for line in log.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if "safety" in r:
                    rows.append(enrich(r, log.parent / "episodes" / r["episode_id"], gains))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--json", type=Path, help="also write the summary here")
    ap.add_argument("--stock-from", type=Path, action="append", default=[],
                    help="another pilot directory whose unshielded stock-scene episodes (same seeds) are the "
                    "reference for the obstacle's own success drop")
    a = ap.parse_args()
    gains: list = []
    rows = load(a.root, gains)
    have_stock = any(pilot.arm_name(r) == "unshielded" for r in rows)
    extra = [r for d in a.stock_from for r in load(d, []) if pilot.arm_name(r) == "unshielded"]
    if have_stock:
        extra = []
    effect = pilot.obstacle_success_effect(rows + extra)
    if not rows:
        raise SystemExit(f"no shield episodes under {a.root}")
    s = summarize_arms(rows)
    cols = ("episodes", "success", "violation", "violation_contact", "violation_dist", "intervention_rate",
            "would_intervene_rate", "dist_false_zeros", "frac_steps_clear_lt_2cm", "frac_steps_clear_lt_5cm",
            "shield_ms_mean", "filter_frac_of_step", "per_step_wall_ratio", "wall_ratio_episode",
            "substep_ms_mean", "substep_only_violation_steps")
    for arm, v in s.items():
        print(f"== {arm}")
        print("   " + "  ".join(f"{c}={v[c]}" for c in cols))
        print(f"   clearance_min per episode (m): {v['clearance_min_per_episode']}")
        print(f"   h_true_min per episode (m^2): {v['h_true_min_per_episode']}")
        print(f"   violated CBF rows by obstacle (policy action, replayed): {v['binding_rows']}")
    print(f"\nobstacle's own success effect (unshielded stock vs unshielded inpath, paired; stock rows from "
          f"{'this pilot' if have_stock else [str(d) for d in a.stock_from] or 'nowhere'}): {effect}")
    g = pilot._pct(gains, (10, 50, 90))
    print(f"\ntracking gain k (monitor arms, {len(gains)} steps): {g}")
    print("shield_ms = CBF filter only; monitor_ms = logging. per_step_wall_ratio = (wall s / steps) vs the "
          "unshielded arm, paired by (task, init state); wall_ratio_episode is confounded by failed episodes "
          "running to max steps. clearance = gripper-obstacle distance with mj_geomDistance false zeros removed.")
    if a.json:
        a.json.write_text(json.dumps({"arms": s, "obstacle_success_effect": effect, "tracking_gain_monitor": g, "tracking_gain_steps": len(gains)},
                                     indent=1))


if __name__ == "__main__":
    main()
