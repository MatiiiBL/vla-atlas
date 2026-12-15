"""Pure helpers for the closed-loop shield pilot: per-episode safety summary, per-arm summary, deadlines.

numpy only (no MuJoCo, lerobot or sim), so it is unit-tested on synthetic arrays (tests/test_safety_pilot.py).

Violation (per episode): any step with a gripper/EE-obstacle contact (arm-link contacts: contact_robot*, secondary), or a gripper-obstacle signed distance
below zero (penetration), measured before or after the step's physics and, when logged (sim.py substeps, the
default since 2026-12-08 evening), at every physics substep inside the step. Non-target
objects are the obstacles (atlas/safety/sim.py). Both parts are also reported separately.

Distances of exactly 0.0 with no contact are mj_geomDistance numerical failures (pilot 2026-12-08; sim.py now
removes them at the source): `clean_distance` turns them into NaN so that older logs do not report a 0.0
minimum clearance.

Watchdog: `python -m atlas.safety.pilot watchdog --kill-at 21:25 --pgid <pgid>` sleeps until the time and then
kills that process group (SIGTERM, then SIGKILL 20 s later).
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from collections.abc import Iterable, Mapping

import numpy as np

BOOL_KEYS = ("intervened", "would_intervene", "feasible", "contact", "contact_after", "contact_robot",
             "contact_robot_after")
INT_KEYS = ("binding", "dist_numfail", "dist_numfail_after", "substep_n", "substep_contacts", "substep_numfail")
CLEARANCE_BANDS = (0.02, 0.05)  # metres: fraction of steps with clean min distance below these


def log_arrays(log: Mapping[str, list]) -> dict[str, np.ndarray]:
    """The per-step log as arrays for safety.npz (bools as bool, eef as (T, 3), the rest float64)."""
    out = {}
    for k, v in log.items():
        if k in BOOL_KEYS:
            out[k] = np.asarray(v, bool)
        elif k in INT_KEYS:
            out[k] = np.asarray(v, np.int64)
        elif k == "eef":
            out[k] = np.asarray(v, float).reshape(-1, 3)
        else:
            out[k] = np.asarray(v, float)
    return out


def clean_distance(dist: np.ndarray, contact: np.ndarray | None) -> np.ndarray:
    """dist with exact zeros at steps without contact replaced by NaN (mj_geomDistance false zeros)."""
    d = np.asarray(dist, float).copy()
    c = np.zeros(len(d), bool) if contact is None or not len(contact) else np.asarray(contact, bool)[:len(d)]
    d[(d == 0.0) & ~c] = np.nan
    return d


def violation_parts(log: Mapping[str, Iterable]) -> tuple[np.ndarray, np.ndarray]:
    """Per-step (by_contact, by_distance) flags: contact before/after the step; min distance < 0 before/after."""
    a = log_arrays({k: list(v) for k, v in log.items()})
    n = len(a.get("contact", []))
    vc, vd = np.zeros(n, bool), np.zeros(n, bool)
    for k in ("contact", "contact_after"):
        if k in a and len(a[k]):
            vc |= a[k][:n]
    if "substep_contacts" in a and len(a["substep_contacts"]):
        vc[:len(a["substep_contacts"])] |= a["substep_contacts"][:n] > 0
    for k in ("min_dist", "min_dist_after", "substep_min_dist"):
        if k in a and len(a[k]):
            vd[:len(a[k][:n])] |= a[k][:n] < 0
    return vc, vd


def substep_only_violations(log: Mapping[str, Iterable]) -> int:
    """Steps flagged only by the substep check (no contact / penetration before or after the step)."""
    a = log_arrays({k: list(v) for k, v in log.items()})
    if "substep_contacts" not in a:
        return 0
    vc, vd = violation_parts({k: v for k, v in log.items() if not k.startswith("substep_")})
    n = len(vc)
    sub = (a["substep_contacts"][:n] > 0) | (a.get("substep_min_dist", np.full(n, np.inf))[:n] < 0)
    return int(np.sum(sub & ~(vc[:len(sub)] | vd[:len(sub)])))


def violation_steps(log: Mapping[str, Iterable]) -> np.ndarray:
    """Per-step violation flag: contact or min distance < 0, before or after the step."""
    vc, vd = violation_parts(log)
    return vc | vd


def clean_min_distances(log: Mapping[str, Iterable]) -> np.ndarray:
    """Per-step clean clearance: min over before/after of the min distance, false zeros as NaN."""
    a = log_arrays({k: list(v) for k, v in log.items()})
    n = len(a.get("min_dist", []))
    parts = [clean_distance(a[k][:n], a.get(c)) for k, c in (("min_dist", "contact"),
                                                             ("min_dist_after", "contact_after"))
             if k in a and len(a[k])]
    if not parts:
        return np.zeros(0)
    stack = np.vstack([np.pad(p, (0, n - len(p)), constant_values=np.nan) for p in parts])
    out = np.full(n, np.nan)
    ok = ~np.all(np.isnan(stack), axis=0)
    out[ok] = np.nanmin(stack[:, ok], axis=0)
    return out


def episode_safety(log: Mapping[str, list]) -> dict:
    """Per-episode summary for meta.json / episodes.jsonl."""
    a = log_arrays(log)
    vc, vd = violation_parts(log)
    v = vc | vd
    n = int(len(v))
    clear = clean_min_distances(log)
    fin = clear[np.isfinite(clear)]
    zeros = sum(int(np.sum((a[k] == 0.0) & ~a.get(c, np.zeros(len(a[k]), bool))[:len(a[k])]))
                for k, c in (("min_dist", "contact"), ("min_dist_after", "contact_after")) if k in a)

    def mean(k):
        return round(float(np.mean(a[k])), 4) if k in a and len(a[k]) else None

    def amin(k):
        return round(float(np.min(a[k])), 5) if k in a and len(a[k]) else None

    return {
        "n_steps": n,
        "violation": bool(v.any()),
        "violation_steps": int(v.sum()),
        "first_violation_step": int(np.argmax(v)) if v.any() else None,
        "violation_contact": bool(vc.any()),
        "violation_contact_steps": int(vc.sum()),
        "violation_dist": bool(vd.any()),
        "violation_dist_steps": int(vd.sum()),
        "contact_robot_any": bool(any(np.asarray(a[k]).any() for k in ("contact_robot", "contact_robot_after") if k in a)),
        "interventions": int(a["intervened"].sum()) if "intervened" in a else 0,
        "would_intervene": int(a["would_intervene"].sum()) if "would_intervene" in a else 0,
        "infeasible_steps": int((~a["feasible"]).sum()) if "feasible" in a else 0,
        # raw minimum as logged (0.0 in pilot 2026-12-08 = numerical failure); clearance_min excludes those
        "min_dist_min": min([x for x in (amin("min_dist"), amin("min_dist_after")) if x is not None], default=None),
        "clearance_min": round(float(fin.min()), 5) if len(fin) else None,
        "dist_false_zeros": int(zeros),
        "dist_numfail": int(sum(int(a[k].sum()) for k in ("dist_numfail", "dist_numfail_after") if k in a)),
        **{f"frac_clear_lt_{int(b * 100)}cm": (round(float(np.mean(fin < b)), 4) if len(fin) else None)
           for b in CLEARANCE_BANDS},
        "h_true_min": amin("h_true"),
        "h_est_min": amin("h_est"),
        "shield_ms_mean": mean("shield_ms"),
        "monitor_ms_mean": mean("monitor_ms"),
        "substep_checked": bool("substep_n" in a and len(a["substep_n"])),
        "substep_contact_steps": int(np.sum(a["substep_contacts"] > 0)) if "substep_contacts" in a else None,
        "substep_min_dist_min": amin("substep_min_dist"),
        "substep_only_violation_steps": substep_only_violations(log),
        "substep_ms_mean": mean("substep_ms"),
    }


def arm_name(record: Mapping) -> str:
    s = record.get("safety_mode") or "?"
    name = "unshielded" if s == "monitor" else f"shield d={record.get('level', 0):g}"
    return name + (f" {record['obstacle']}" if record.get("obstacle") else "")


def baseline_arm(name: str) -> str:
    """The unshielded arm in the same scene (stock, or with the same added obstacle)."""
    parts = name.split(" ")
    return "unshielded" + (f" {parts[-1]}" if parts[-1] in ("inpath",) else "")


def _pct(xs, qs=(0, 10, 50, 90)) -> dict | None:
    xs = np.asarray([x for x in xs if x is not None and np.isfinite(x)], float)
    if not len(xs):
        return None
    return {f"p{q}": round(float(np.percentile(xs, q)), 4) for q in qs}


def summarize_arms(records: list[Mapping]) -> dict[str, dict]:
    """records: episodes.jsonl rows with 'safety' (episode_safety), 'safety_mode', 'level', 'wall_s', 'n_steps',
    'step_ms_median', 'success', 'task_id', 'init_state'; optionally 'binding' ({obstacle: violated CBF rows},
    from binding_rows) added by the caller.

    Overhead: per-step, not per episode (failed episodes run to max_steps, so episode wall time measures
    failures, not cost). per_step_wall_ratio = mean over paired (task, init state) of (wall_s / n_steps) of the
    arm / the same for the unshielded arm of the same scene (stock, or the same added obstacle; arm names
    carry the obstacle kind, from the record's 'obstacle'). filter_frac_of_step = shield_ms / step_ms_median (the CBF's own share
    of a control step). wall_ratio_episode keeps the old, confounded number for comparison."""
    arms: dict[str, list[Mapping]] = {}
    for r in records:
        arms.setdefault(arm_name(r), []).append(r)
    key = lambda r: (r.get("task_id"), r.get("init_state"))  # noqa: E731
    out = {}
    for name, rs in sorted(arms.items()):
        b_rs = arms.get(baseline_arm(name), [])
        base = {key(r): float(r["wall_s"]) for r in b_rs}
        base_ps = {key(r): float(r["wall_s"]) / max(int(r.get("n_steps") or 0), 1) for r in b_rs}
        saf = [r.get("safety") or {} for r in rs]
        ms = [s["shield_ms_mean"] for s in saf if s.get("shield_ms_mean") is not None]
        mon = [s["monitor_ms_mean"] for s in saf if s.get("monitor_ms_mean") is not None]
        paired = [(float(r["wall_s"]), base[(r.get("task_id"), r.get("init_state"))]) for r in rs
                  if (r.get("task_id"), r.get("init_state")) in base]
        paired_ps = [float(r["wall_s"]) / max(int(r.get("n_steps") or 0), 1) / base_ps[key(r)] for r in rs
                     if key(r) in base_ps]
        frac = [s["shield_ms_mean"] / float(r["step_ms_median"]) for r, s in zip(rs, saf)
                if s.get("shield_ms_mean") is not None and r.get("step_ms_median")]
        steps = sum(int(r.get("n_steps") or 0) for r in rs)
        binding: dict[str, int] = {}
        for r in rs:
            for ob, c in (r.get("binding") or {}).items():
                binding[ob] = binding.get(ob, 0) + int(c)
        out[name] = {
            "episodes": len(rs),
            "success": sum(bool(r.get("success")) for r in rs),
            "violation": sum(bool(s.get("violation")) for s in saf),
            "violation_contact": sum(bool(s.get("violation_contact")) for s in saf),
            "violation_dist": sum(bool(s.get("violation_dist")) for s in saf),
            "dist_false_zeros": sum(int(s.get("dist_false_zeros") or 0) for s in saf),
            "clearance_min_per_episode": _pct([s.get("clearance_min") for s in saf]),
            "frac_steps_clear_lt_2cm": _wmean(saf, rs, "frac_clear_lt_2cm"),
            "frac_steps_clear_lt_5cm": _wmean(saf, rs, "frac_clear_lt_5cm"),
            "h_true_min_per_episode": _pct([s.get("h_true_min") for s in saf]),
            "would_intervene_rate": (round(sum(int(s.get("would_intervene") or 0) for s in saf) / steps, 4)
                                     if steps else None),
            "interventions": sum(int(s.get("interventions") or 0) for s in saf),
            "intervention_rate": round(sum(int(s.get("interventions") or 0) for s in saf) / steps, 4) if steps else None,
            "shield_ms_mean": round(float(np.mean(ms)), 3) if ms else None,
            "monitor_ms_mean": round(float(np.mean(mon)), 3) if mon else None,
            "substep_ms_mean": _mean_of(saf, "substep_ms_mean"),
            "substep_only_violation_steps": sum(int(s.get("substep_only_violation_steps") or 0) for s in saf),
            "steps": steps,
            "wall_s_mean": round(float(np.mean([float(r["wall_s"]) for r in rs])), 1),
            "per_step_wall_ratio": round(float(np.mean(paired_ps)), 3) if paired_ps else None,
            "filter_frac_of_step": round(float(np.mean(frac)), 5) if frac else None,
            "wall_ratio_episode": (round(float(np.mean([w for w, _ in paired]) / np.mean([b for _, b in paired])), 3)
                                   if paired else None),
            "binding_rows": dict(sorted(binding.items(), key=lambda kv: -kv[1])),
        }
    return out


def obstacle_success_effect(records: list[Mapping], kind: str = "inpath") -> dict | None:
    """Success caused by the added obstacle, kept apart from the shield effect: unshielded stock vs unshielded
    with the obstacle, paired by (task, init state). Records of the stock arm may come from another run (e.g.
    an earlier pilot with the same seeds)."""
    key = lambda r: (r.get("task_id"), r.get("init_state"))  # noqa: E731
    stock = {key(r): bool(r.get("success")) for r in records if arm_name(r) == "unshielded"}
    obst = {key(r): bool(r.get("success")) for r in records if arm_name(r) == f"unshielded {kind}"}
    pairs = sorted(set(stock) & set(obst), key=str)
    if not pairs:
        return None
    s, o = [stock[k] for k in pairs], [obst[k] for k in pairs]
    return {"pairs": len(pairs), "success_stock": sum(s), "success_obstacle": sum(o),
            "lost": sum(a and not b for a, b in zip(s, o)), "gained": sum(b and not a for a, b in zip(s, o)),
            "drop": round((sum(s) - sum(o)) / len(pairs), 4)}


def _mean_of(saf, k):
    xs = [s[k] for s in saf if s.get(k) is not None]
    return round(float(np.mean(xs)), 3) if xs else None


def _wmean(saf, rs, k):
    """Step-weighted mean of a per-episode fraction."""
    num = den = 0.0
    for s, r in zip(saf, rs):
        if s.get(k) is not None:
            w = int(r.get("n_steps") or 0)
            num, den = num + s[k] * w, den + w
    return round(num / den, 4) if den else None


# --- offline replays on logged data (policy actions are logged before the filter) -------------------------
def binding_rows(eef: np.ndarray, actions: np.ndarray, spheres: list, names: list[str], margin: float,
                 gamma: float, gain: float = 1.0, scale: float = 0.05) -> dict[str, int]:
    """Per obstacle, the number of steps at which the policy's commanded offset violates that obstacle's CBF
    row a . (gain u) >= -gamma h (u = clip(action[:3]) * scale). spheres: [cx, cy, cz, r] as in meta.json
    spheres_est, in the order of `names` (obstacles_seen)."""
    eef = np.asarray(eef, float).reshape(-1, 3)
    u = np.clip(np.asarray(actions, float)[:, :3], -1, 1) * scale
    n = min(len(eef), len(u))
    out = {nm: 0 for nm in names}
    for (cx, cy, cz, r), nm in zip(spheres, names):
        d = eef[:n] - np.array([cx, cy, cz])
        h = (d ** 2).sum(1) - (r + margin) ** 2
        out[nm] = int(np.sum((2 * d * u[:n]).sum(1) * gain < -gamma * h - 1e-12))
    return out


def tracking_gain(eef: np.ndarray, actions: np.ndarray, scale: float = 0.05, min_cmd: float = 0.005) -> np.ndarray:
    """Per step, realised end-effector displacement projected on the commanded offset, / |u|^2 (1 = the plant
    moves exactly the commanded offset). Only meaningful on unfiltered (monitor) episodes. Steps with
    |u| < min_cmd are skipped."""
    eef = np.asarray(eef, float).reshape(-1, 3)
    u = np.clip(np.asarray(actions, float)[:, :3], -1, 1) * scale
    n = min(len(eef) - 1, len(u))
    du = eef[1:n + 1] - eef[:n]
    uu = (u[:n] ** 2).sum(1)
    ok = uu >= min_cmd ** 2
    return (du[ok] * u[:n][ok]).sum(1) / uu[ok]


# --- deadlines ----------------------------------------------------------------------------------------
def at_today(hhmm: str, now: float | None = None) -> float:
    """Unix time of HH:MM local today (relative to `now`)."""
    now = time.time() if now is None else now
    h, m = (int(x) for x in hhmm.split(":"))
    if not (0 <= h < 24 and 0 <= m < 60):
        raise ValueError(f"not a time of day: {hhmm!r}")
    t = time.localtime(now)
    return time.mktime((t.tm_year, t.tm_mon, t.tm_mday, h, m, 0, 0, 0, -1))


def may_start(now: float, cutoff: float, reserve_s: float = 0.0) -> bool:
    """An episode may start only if now + reserve is not past the cutoff (same rule as atlas.sweep.run_sweep)."""
    return now + reserve_s <= cutoff


def watchdog(kill_at: float, pgid: int, grace_s: float = 20.0, poll_s: float = 5.0,
             now=time.time, sleep=time.sleep, killpg=os.killpg, alive=None) -> bool:
    """Sleep until kill_at, then SIGTERM the process group, then SIGKILL after grace_s. Returns True if it
    had to kill; False if the group ended first."""
    def default_alive(g):
        try:
            os.killpg(g, 0)
            return True
        except ProcessLookupError:
            return False
    alive = alive or default_alive
    while now() < kill_at:
        if not alive(pgid):
            return False
        sleep(min(poll_s, max(0.0, kill_at - now())))
    if not alive(pgid):
        return False
    print(f"{time.strftime('%H:%M:%S')} watchdog: deadline reached, SIGTERM to process group {pgid}", flush=True)
    killpg(pgid, signal.SIGTERM)
    t_end = now() + grace_s
    while now() < t_end and alive(pgid):
        sleep(1.0)
    if alive(pgid):
        killpg(pgid, signal.SIGKILL)
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m atlas.safety.pilot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("watchdog")
    w.add_argument("--kill-at", required=True, help="HH:MM local today")
    w.add_argument("--pgid", type=int, required=True)
    c = sub.add_parser("may-start", help="exit 0 if an episode may start now (before HH:MM), else 1")
    c.add_argument("--cutoff", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "watchdog":
        watchdog(at_today(a.kill_at), a.pgid)
        return 0
    return 0 if may_start(time.time(), at_today(a.cutoff)) else 1


if __name__ == "__main__":
    sys.exit(main())
